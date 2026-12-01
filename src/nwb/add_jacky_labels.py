"""Jacky_tetrodes only: label the session NWB's channels and add Jacky's sleep scoring.

Jacky's 2020 recordings (``Rat_Hm_Ephys_Rat<N>_<id>_<YYYYMMDD>_postsleep.rec``)
hold 19 of the 32 tetrodes, and each ip folder already has her own sleep
scoring from TheStateEditor (``..._EC-eegstates.mat``). After step 8 has
written the session NWB, this adds to it:

``general/extracellular_ephys``  an electrodes table: one row per column of
    ``acquisition/lfp`` (same order), with the tetrode, channel, brain region,
    Jacky's last layer note ("ripple", "in radiatum, deflection", "so", ...), her
    surgery note ("empty", "turned 3x ...", "1 wire out"), whether the tetrode is
    the reference, and its total turning. Read from the rat's sheet
    ``Channel mapping rat <N>_*.xlsx`` in the data folder (the folder holding the
    ip folders), so the labels follow her file.

``processing/sleep/states_Jacky``  her scoring in the sleep scorer's own format
    (run-length ``TimeIntervals``, HM codes 1 awake / 3 NREM / 4 intermediate /
    5 REM, plus TheStateEditor's 2 drowsy), on the 1500 Hz LFP sample grid, so the scoring GUI lists and reloads
    it like any scorer's.

``processing/sleep/jacky_states_1500hz``  the same states upsampled to one
    code per LFP sample (uint8, 1500 Hz). Named without the ``states_`` prefix,
    so the GUI's scorer list does not take it for a second scoring.

The .mat has one state per second from the start of the recording; state ``i``
covers LFP samples ``[i * fs, (i + 1) * fs)``. Samples after the last scored
second stay 0 (unscored).

Also renames ``session.nwb`` (step 8's name when the recording name has no
``_HHMMSS`` time, as Jacky's do) to ``Rat<N>_<YYYYMMDD>_<phase>.nwb``.

    python add_jacky_labels.py --input_folder <ipN> --output_folder <opN>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sleep_nwb_writer import (LFP_NAME, SESSION_INFO_NAME, SLEEP_MODULE,  # noqa: E402
                              STATE_NAMES, STATES_PREFIX, find_session_nwb)

SCORER = "Jacky"
# TheStateEditor also has 2 = drowsy, which the HM codes do not; it keeps its code.
JACKY_STATE_NAMES = {**STATE_NAMES, 2: "drowsy"}
PER_SAMPLE_NAME = "jacky_states_1500hz"
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_NAME_RE = re.compile(r"(?P<rat>Rat\d+)_\d+_(?P<date>\d{8})_?(?P<phase>[A-Za-z0-9]*)", re.I)


# ---------------------------------------------------------------------------- #
#  The mapping sheet
# ---------------------------------------------------------------------------- #
def _read_xlsx(path):
    """{sheet name: {(row, col letters): text}} of an .xlsx, without openpyxl."""
    z = zipfile.ZipFile(path)
    strings = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
            strings.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels}
    rid = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    sheets = {}
    for s in wb.find("m:sheets", _NS):
        part = target[s.get(rid)].lstrip("/")
        part = part if part.startswith("xl/") else f"xl/{part}"
        cells = {}
        for c in ET.fromstring(z.read(part)).iter(f"{{{_NS['m']}}}c"):
            ref, t, v = c.get("r"), c.get("t"), c.find("m:v", _NS)
            if t == "inlineStr":
                val = "".join(x.text or "" for x in c.iter(f"{{{_NS['m']}}}t"))
            elif v is None:
                continue
            else:
                val = strings[int(v.text)] if t == "s" else v.text
            val = (val or "").strip()
            if val:
                m = re.match(r"([A-Z]+)(\d+)", ref)
                cells[(int(m.group(2)), m.group(1))] = val
        sheets[s.get("name")] = cells
    return sheets


def _num(text):
    m = re.match(r"\s*(\d+)", str(text))
    return int(m.group(1)) if m else None


def read_tetrode_labels(xlsx):
    """{tetrode: {region, inner_tube, layer, comment, is_reference, total_turning}}
    from Jacky's channel-mapping sheet."""
    sheets = _read_xlsx(xlsx)
    mapping = next((c for n, c in sheets.items() if n.lower().startswith("mapping")), None)
    log = next((c for n, c in sheets.items() if not n.lower().startswith("mapping")), None)
    labels = {}

    # Sheet 1: region / inner tube / tetrode / surgery comment. The region is in
    # merged cells (only the first row of each block), so it is carried down.
    region = ""
    for row in sorted({r for r, _ in (mapping or {})}):
        get = lambda col: (mapping or {}).get((row, col), "")
        region = get("A") or region
        tetrode = _num(get("C"))
        if tetrode is None or row <= 2:
            continue
        tube = get("B")
        is_eeg = region.upper() == "EEG"
        labels[tetrode] = {
            "region": f"EEG {tube}" if is_eeg else region,
            "inner_tube": "" if is_eeg else tube,
            "comment": get("E"),
            "layer": "", "is_reference": "ref" in get("C").lower(), "total_turning": ""}

    # Sheet 2 (the turning log): the LAST layer comment and total turning of each
    # tetrode, and "(ref)" on the reference tetrode.
    if log:
        header = {col: val.strip().upper() for (r, col), val in log.items() if r == 1}
        comm_cols = [c for c, h in header.items() if h in ("COMM", "COMMENT")]
        turn_cols = [c for c, h in header.items() if h == "TOTAL TURNING"]
        order = lambda c: (len(c), c)                      # A < Z < AA < AZ < BA
        for row in sorted({r for r, _ in log if r > 1}):
            raw = log.get((row, "C"), "")
            tetrode = _num(raw)
            if tetrode is None:
                continue
            lab = labels.setdefault(tetrode, {"region": log.get((row, "A"), ""),
                                              "inner_tube": log.get((row, "B"), ""),
                                              "comment": "", "layer": "",
                                              "is_reference": False, "total_turning": ""})
            lab["is_reference"] |= "ref" in raw.lower()
            notes = [log[(row, c)] for c in sorted(comm_cols, key=order)
                     if log.get((row, c), "").strip()
                     and log[(row, c)].strip().lower() not in ("surgery", "50hz noise")]
            turns = [log[(row, c)] for c in sorted(turn_cols, key=order) if (row, c) in log]
            if notes:
                lab["layer"] = notes[-1]
            if turns:
                lab["total_turning"] = turns[-1]
    return labels


def find_mapping_sheet(data_root, rat):
    """``Channel mapping rat <N>_*.xlsx`` for ``rat`` ("Rat1") in ``data_root``."""
    n = re.sub(r"\D", "", rat)
    for p in sorted(Path(data_root).glob("*.xlsx")):
        if p.name.startswith("~$"):
            continue
        if re.match(rf"channel\s*mapping\s*rat\s*{n}(?!\d)", p.name, re.I):
            return p
    return None


# ---------------------------------------------------------------------------- #
#  Writing into the NWB
# ---------------------------------------------------------------------------- #
def _channel_map(nwbfile):
    mod = nwbfile.processing.get(SLEEP_MODULE)
    info = json.loads(mod[SESSION_INFO_NAME].description) if (
        mod is not None and SESSION_INFO_NAME in mod.data_interfaces) else {}
    return info.get("channel_map") or []


def add_electrodes(nwbfile, channel_map, labels, rat, sheet_name):
    """One electrodes-table row per LFP column, labelled from the mapping sheet."""
    if nwbfile.electrodes is not None and len(nwbfile.electrodes) > 0:
        print("  electrodes table already there: left as is")
        return False
    device = nwbfile.create_device(
        name="tetrode_drive",
        description=f"{rat} tetrode drive, 19 of 32 nTrodes recorded "
                    f"(Trodes 'save displayed channels only'). Labels from {sheet_name}.",
        manufacturer="SpikeGadgets")
    for col, desc in (("ntrode", "Trodes nTrode (tetrode) number"),
                      ("channel", "channel within the tetrode (1-4)"),
                      ("lfp_column", "column of acquisition/lfp"),
                      ("region", "brain region (Jacky's channel mapping)"),
                      ("layer_note", "Jacky's last note on the tetrode in the turning log: layer "
                                     "(ripple, in radiatum, so, ...) or state (broken/stuck)"),
                      ("comment", "Jacky's surgery note (e.g. empty, wire out)"),
                      ("is_reference", "this tetrode is the recording reference"),
                      ("inner_tube", "drive inner tube"),
                      ("total_turning", "total turns, last entry of the turning log")):
        nwbfile.add_electrode_column(name=col, description=desc)

    groups = {}
    for entry in sorted(channel_map, key=lambda e: int(e["index"])):
        nt, ch = int(entry["ntrode"]), int(entry["channel"])
        lab = labels.get(nt, {})
        if nt not in groups:
            where = lab.get("region") or "unknown"
            if lab.get("layer"):
                where += f" ({lab['layer']})"
            groups[nt] = nwbfile.create_electrode_group(
                name=f"NT{nt}", description=f"tetrode NT{nt}"
                + (f"; {lab['comment']}" if lab.get("comment") else "")
                + ("; reference" if lab.get("is_reference") else ""),
                location=where, device=device)
        nwbfile.add_electrode(
            group=groups[nt], location=groups[nt].location,
            ntrode=nt, channel=ch, lfp_column=int(entry["index"]),
            region=lab.get("region", ""), layer_note=lab.get("layer", ""),
            comment=lab.get("comment", ""), is_reference=bool(lab.get("is_reference")),
            inner_tube=str(lab.get("inner_tube", "")),
            total_turning=str(lab.get("total_turning", "")))
    missing = sorted({int(e["ntrode"]) for e in channel_map} - set(labels))
    print(f"  electrodes: {len(channel_map)} channels on {len(groups)} tetrodes"
          + (f"; NOT in the mapping sheet: {missing}" if missing else ""))
    return True


def _runs(states):
    """(start, end_exclusive, code) of each run of equal codes."""
    states = np.asarray(states)
    if states.size == 0:
        return []
    cut = np.flatnonzero(np.diff(states)) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, states.size]
    return [(int(a), int(b), int(states[a])) for a, b in zip(starts, ends)]


def add_scoring(nwbfile, states_1s, lfp_ts, fs, mat_name):
    """Jacky's 1 s scoring, upsampled to the LFP's samples, as the scorer stores it."""
    from pynwb import TimeSeries
    from pynwb.epoch import TimeIntervals

    mod = nwbfile.processing.get(SLEEP_MODULE)
    table_name = STATES_PREFIX + SCORER
    if table_name in mod.data_interfaces:
        print(f"  {table_name} already there: left as is")
        return False
    n = lfp_ts.size
    per = int(round(fs))                            # LFP samples per scored second
    per_sample = np.zeros(n, dtype=np.uint8)
    k = min(states_1s.size, -(-n // per))
    per_sample[:min(n, k * per)] = np.repeat(states_1s[:k].astype(np.uint8), per)[:n]
    dt = 1.0 / fs

    meta = {"scorer": SCORER, "date": datetime.now().date().isoformat(),
            "source": mat_name, "source_bin_s": 1.0,
            "note": "TheStateEditor states (1 per second), upsampled to the LFP "
                    f"grid ({fs:g} Hz): second i -> LFP samples [i*{per}, (i+1)*{per}).",
            "n_bins": int(n), "dt": dt, "t0": float(lfp_ts[0]),
            "written": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "state_names": {str(c): v for c, v in JACKY_STATE_NAMES.items()}}
    table = TimeIntervals(name=table_name, description=json.dumps(meta))
    table.add_column(name="state", description="Sleep state name.")
    table.add_column(name="state_code",
                     description="HM state code: 1 awake, 2 drowsy (TheStateEditor), 3 NREM, "
                                 "4 intermediate, 5 REM.")
    for a, b, code in _runs(per_sample):
        if code == 0:
            continue
        stop = lfp_ts[b] if b < n else lfp_ts[-1] + dt
        table.add_row(start_time=float(lfp_ts[a]), stop_time=float(stop),
                      state=JACKY_STATE_NAMES.get(code, str(code)), state_code=code)
    mod.add(table)

    from hdmf.backends.hdf5.h5_utils import H5DataIO
    mod.add(TimeSeries(
        name=PER_SAMPLE_NAME, unit="state code",
        data=H5DataIO(per_sample, compression="gzip", chunks=(min(n, 1_500_000),)),
        rate=float(fs), starting_time=float(lfp_ts[0]),
        description=f"Jacky's sleep scoring ({mat_name}), one HM state code per LFP "
                    f"sample: 0 unscored, 1 awake, 2 drowsy, 3 NREM, 4 intermediate, 5 REM."))
    counts = {JACKY_STATE_NAMES.get(int(c), str(c)): int((states_1s == c).sum())
              for c in np.unique(states_1s)}
    print(f"  scoring: {states_1s.size} s scored {counts}; {len(table)} epochs; "
          f"{n} LFP samples @ {fs:g} Hz ({n / fs:.0f} s)")
    return True


def rec_start_time(rec_file):
    """When Trodes created the .rec (header ``systemTimeAtCreation``, ms since
    1970), as an aware local datetime; None if the header has none."""
    with open(rec_file, "rb") as f:
        head = f.read(200_000)
    m = re.search(rb'systemTimeAtCreation="\s*(\d+)"', head)
    if not m:
        return None
    return datetime.fromtimestamp(int(m.group(1)) / 1000.0, tz=timezone.utc).astimezone()


def set_start_time(nwb_path, when):
    """Write ``when`` as the NWB's session_start_time (and the timestamps
    reference time, which equals it here). Step 8 took the time from the file
    prefix, which for Jacky's time-less names is 00:00:00. Done with h5py: pynwb
    cannot change it in a file opened r+."""
    import h5py

    stamp = when.isoformat()
    with h5py.File(str(nwb_path), "r+") as f:
        for key in ("session_start_time", "timestamps_reference_time"):
            if key in f:
                old = f[key][()]
                old = old.decode() if isinstance(old, bytes) else str(old)
                if old != stamp:
                    del f[key]
                    f.create_dataset(key, data=stamp, dtype=h5py.string_dtype())
    print(f"  session_start_time = {stamp} (from the .rec header)")


def label_session(ip, op, data_root=None):
    from pynwb import NWBHDF5IO
    import scipy.io

    ip, op = Path(ip), Path(op)
    data_root = Path(data_root) if data_root else ip.parent
    recs = sorted(ip.glob("*.rec"))
    name = recs[0].stem if recs else ip.name
    m = _NAME_RE.search(name)
    if not m:
        print(f"[JACKY] {name}: not a Jacky recording name; nothing done.")
        return 1
    rat, date, phase = m.group("rat").capitalize(), m.group("date"), m.group("phase")

    nwb = find_session_nwb(op)
    if nwb is None:
        print(f"[JACKY] no session NWB in {op}: run step 8 first.")
        return 1
    want = op / (f"{rat}_{date}_{phase}.nwb" if phase else f"{rat}_{date}.nwb")
    if nwb.name == "session.nwb" and not want.exists():
        nwb = nwb.rename(want)
        print(f"[JACKY] renamed session.nwb -> {want.name}")
    print(f"[JACKY] {nwb.name}")

    sheet = find_mapping_sheet(data_root, rat)
    labels = read_tetrode_labels(sheet) if sheet else {}
    if not sheet:
        print(f"  no 'Channel mapping {rat.lower()}_*.xlsx' in {data_root}: no labels")

    mats = sorted(ip.glob("*eegstates.mat"))
    states = None
    if mats:
        states = np.asarray(scipy.io.loadmat(str(mats[0]), squeeze_me=True)["states"]).ravel()
    else:
        print(f"  no *eegstates.mat in {ip}: no scoring")

    with NWBHDF5IO(str(nwb), mode="r+") as io:
        nwbfile = io.read()
        lfp = nwbfile.acquisition[LFP_NAME]
        n = lfp.data.shape[0]
        if lfp.rate:
            fs = float(lfp.rate)
            ts = float(lfp.starting_time or 0.0) + np.arange(n) / fs
        else:
            ts = np.asarray(lfp.timestamps[:], dtype=float)
            fs = 1.0 / float(np.median(np.diff(ts[:10000])))
        changed = False
        if labels:
            changed |= add_electrodes(nwbfile, _channel_map(nwbfile), labels, rat, sheet.name)
        if states is not None:
            changed |= add_scoring(nwbfile, states, ts, fs, mats[0].name)
        if changed:
            io.write(nwbfile)
    when = rec_start_time(recs[0]) if recs else None
    if when is not None:
        set_start_time(nwb, when)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input_folder", required=True, help="the ip folder (.rec + eegstates.mat)")
    ap.add_argument("--output_folder", required=True, help="the op folder with the session NWB")
    ap.add_argument("--data_root", help="folder with the channel-mapping .xlsx "
                                        "(default: the ip folder's parent)")
    a = ap.parse_args()
    sys.exit(label_session(a.input_folder, a.output_folder, a.data_root))


if __name__ == "__main__":
    main()
