"""All-channel LFP from the wideband ``.rec`` (or an old ``*.raw/*_group0.dat``).

Trodes ``exportLFP`` writes ONE channel per nTrode (the workspace's LFP channel),
so it gave 32 of the 128 channels (the retired step e). This builds the LFP for every channel
straight from the 30 kHz wideband instead, mirroring exportLFP's settings:

    int16 x 0.195 uV -> low-pass 700 Hz (zero-phase Butterworth) -> keep every
    20th sample (30 kHz -> 1500 Hz)

The filter runs forward-backward, so theta/gamma phases are not shifted.

The wideband is read from the ``.rec`` itself (``trodes_rec.open_rec``), so step 1
no longer has to make the raw export. It is read WITHOUT Trodes' rawRef: every
channel stays single-ended (against the headstage reference), instead of having
one reference channel subtracted from it as ``trodesexport -raw`` does. Folders
that still have ``<recording>.raw/`` but no ``.rec`` use that export, whose
rawRef is already in the samples and cannot be taken out again.

Column ``k`` of the result is hardware channel ``k`` of the raw export — the
same id the sorter and ``sorting.nt_to_channel`` use, i.e. nTrode ``k//4 + 1``,
channel ``k%4 + 1``.

The result is written chunk by chunk (in parallel) into a float32 ``.npy`` on
disk and returned memory-mapped, so a multi-hour, 128-channel session (~8 GB at
1500 Hz) never has to fit in RAM.
"""

import io
import sys
from pathlib import Path

import numpy as np

# machine.py (src/tools) fits the number of worker processes to this computer.
sys.path.append(str(Path(__file__).resolve().parent.parent / "tools"))
import machine  # noqa: E402

RAW_FS = 30000.0        # raw acquisition rate (Hz)
GAIN = 0.195            # uV per bit (as in sorting.py)
LFP_LOWPASS = 700.0     # Hz — as exportLFP -lfplowpass 700 (the retired step e)
FILTER_ORDER = 4
FILTER_MARGIN_MS = 50.0 # chunk-edge padding; the 700 Hz filter settles in a few ms
CH_PER_TETRODE = 4

# RAM one worker process needs here, for machine.step_n_jobs(). A worker filters
# 10 s of all 128 channels at 30 kHz at a time: ~150 MB as float32, and the
# forward-backward filter holds a few copies of it.
LFP_GB_PER_WORKER = 2.0

# What the LFP is referenced to. Stored in the NWB (session_info.lfp_reference)
# so a re-run can tell whether the LFP already there was made the same way.
REF_NONE = "none"                       # .rec read single-ended (no rawRef)
REF_RAW_EXPORT = "trodes_raw_export"    # old trodesexport -raw .dat: rawRef baked in
REF_EXPORTLFP = "trodes_exportlfp"      # old exportLFP .dat: Trodes' LFP reference


def lfp_reference(sessions):
    """The reference label (above) for an LFP built from these raw sessions."""
    from_rec = {s["file"].suffix.lower() == ".rec" for s in sessions}
    if from_rec == {True}:
        return REF_NONE
    if from_rec == {False}:
        return REF_RAW_EXPORT
    return "mixed"                      # some .rec, some raw export


def find_raw_sessions(input_folder):
    """``[{'name', 'file'}]`` for every recording's 30 kHz wideband source.

    The ``<recording>.rec`` itself, else (for folders exported before step 1
    dropped ``-raw``) its ``<recording>.raw/*_group0.dat``. ``name`` is the
    recording name either way — the same as the ``<recording>.LFP`` folder
    exportLFP makes, so session_boundaries match. Sorted by name ==
    chronological (the Trodes name embeds YYYYMMDD_HHMMSS).
    """
    from trodes_rec import find_rec_files

    base = Path(input_folder)
    by_name = {f.stem: f for f in find_rec_files(base)}
    for d in (d for d in base.glob("*.raw") if d.is_dir()):
        dats = sorted(f for f in d.glob("*_group0.dat")
                      if not f.name.startswith("._"))
        if dats and d.stem not in by_name:
            by_name[d.stem] = dats[0]
    return [{"name": k, "file": by_name[k]} for k in sorted(by_name)]


def _open_raw(src):
    """A file-backed SpikeInterface recording of one .rec / raw .dat (never loaded)."""
    import spikeinterface.full as si
    from readTrodesExtractedDataFile3 import trodesBinaryLayout

    if src.suffix.lower() == ".rec":
        from trodes_rec import open_rec
        # apply_raw_ref=False: Trodes' rawRef would subtract one channel from
        # every channel, mixing that channel's own LFP (and spikes) into all of
        # them. The LFP keeps each channel's own signal instead.
        return open_rec(src, apply_raw_ref=False)
    lay = trodesBinaryLayout(str(src))
    if lay is None:
        raise RuntimeError(f"{src.name}: not a plain interleaved raw export")
    return si.read_binary(str(src), sampling_frequency=RAW_FS,
                          dtype=lay["dtype"], num_channels=lay["n_channels"],
                          file_offset=lay["offset"], time_axis=0)


def _npy_header(shape, dtype=np.float32):
    """The bytes of a version-1.0 .npy header for a C-ordered array."""
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        buf, {"descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
              "fortran_order": False, "shape": tuple(int(n) for n in shape)})
    return buf.getvalue()


def build_lfp_from_raw(sessions, out_npy, output_rate=1500.0, n_jobs=None,
                       log=print):
    """Low-pass + decimate every channel of every session into ``out_npy``.

    Each session is filtered on its own (no filter ringing across a recording
    boundary), then the sessions are joined sample after sample — the same
    gapless concatenation the exportLFP path does.

    Returns ``(lfp, fs, boundaries, channel_map)``: ``lfp`` is a read-only
    ``(n_samples, n_channels)`` float32 memmap of ``out_npy`` in uV;
    ``boundaries`` is ``[{'name', 'start', 'n'}]`` in LFP samples;
    ``channel_map`` is ``[{'index', 'ntrode', 'channel', 'source_file'}]``.
    ``n_jobs`` defaults to what fits this computer: its cores and RAM, shared
    with the other sessions the runner is doing at the same time
    (``src/tools/machine.py``; ``N_JOBS`` in the config file forces a number).
    """
    import scipy.signal
    import spikeinterface.full as si
    import spikeinterface.preprocessing as spre

    if n_jobs is None:
        n_jobs = machine.step_n_jobs(gb_per_worker=LFP_GB_PER_WORKER)
    log(f"  LFP: {n_jobs} worker process(es) (n_jobs)")
    factor = RAW_FS / float(output_rate)
    if abs(factor - round(factor)) > 1e-9:
        raise ValueError(f"output rate {output_rate} Hz must divide {RAW_FS:.0f} Hz")
    factor = int(round(factor))
    fs = RAW_FS / factor

    # SpikeInterface only builds band/high-pass filters itself; a low-pass goes
    # in as coefficients.
    sos = scipy.signal.butter(FILTER_ORDER, LFP_LOWPASS, btype="lowpass",
                              fs=RAW_FS, output="sos")

    recs, boundaries, start = [], [], 0
    n_ch = None
    tetrode_of = None            # [(ntrode, channel)] per column, from the .rec header
    for s in sessions:
        raw = _open_raw(s["file"])
        if n_ch is None:
            n_ch = raw.get_num_channels()
            tetrode_of = _column_tetrodes(raw)
        elif raw.get_num_channels() != n_ch:
            raise RuntimeError(f"{s['file'].name} has {raw.get_num_channels()} "
                               f"channels, the first session {n_ch}")
        lp = spre.filter(raw, coeff=sos, filter_mode="sos",
                         margin_ms=FILTER_MARGIN_MS, dtype="float32")
        rec = spre.scale(spre.decimate(lp, factor), gain=GAIN, dtype="float32")
        n = rec.get_num_samples()
        log(f"    • {s['name']}: {raw.get_num_samples()} raw samples "
            f"-> {n} @ {fs:g} Hz, {n_ch} ch")
        if s["file"].suffix.lower() != ".rec":
            log(f"      ⚠ old raw export: Trodes' rawRef is already subtracted "
                f"in it (only a .rec gives the LFP without it)")
        recs.append(rec)
        boundaries.append({"name": s["name"], "start": start, "n": n})
        start += n

    rec = recs[0] if len(recs) == 1 else si.concatenate_recordings(recs)
    shape = (rec.get_num_samples(), n_ch)

    # write_binary_recording recreates the file and leaves `byte_offset` bytes
    # of zeros in front, so the .npy header goes in after the samples.
    out_npy = Path(out_npy)
    header = _npy_header(shape)
    log(f"  Low-pass {LFP_LOWPASS:g} Hz + decimate x{factor} -> {out_npy.name} "
        f"({shape[0] * shape[1] * 4 / 2**30:.1f} GiB)")
    si.write_binary_recording(rec, file_paths=out_npy, dtype="float32",
                              add_file_extension=False, byte_offset=len(header),
                              n_jobs=n_jobs, chunk_duration="10s",
                              progress_bar=True)
    with open(out_npy, "r+b") as f:
        f.write(header)

    channel_map = [{"index": k, "ntrode": tetrode_of[k][0], "channel": tetrode_of[k][1],
                    "source_file": sessions[0]["file"].name}
                   for k in range(n_ch)]
    return np.load(out_npy, mmap_mode="r"), fs, boundaries, channel_map


def _column_tetrodes(raw):
    """``[(ntrode, channel)]`` for each column of a raw recording.

    A .rec carries each column's nTrode (open_rec); a full recording has them in
    order (NT1 ch1..4, NT2, ...), but one saved with only some tetrodes (e.g.
    Jacky_tetrodes: NT2, NT4, NT7, ...) does not, so the header's are used. A raw
    .dat export has none: then column k is NT k//4+1, ch k%4+1, as always."""
    n = raw.get_num_channels()
    ntrodes = raw.get_property("ntrode")
    if ntrodes is None:
        return [(k // CH_PER_TETRODE + 1, k % CH_PER_TETRODE + 1) for k in range(n)]
    out, seen = [], {}
    for nt in (int(t) for t in ntrodes):
        seen[nt] = seen.get(nt, 0) + 1
        out.append((nt, seen[nt]))
    return out
