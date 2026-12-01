import gc
import os
import sys
import json
import shutil
import traceback
from datetime import datetime
from pathlib import Path
import numpy as np

# Built-in fallback used only when the config file has no entry for a rat.
# Keys are matched against the lowercased file stem prefix (e.g. "rat1").
DEFAULT_BAD_CHANNELS = {
    "rat1": [0, 1, 2, 3,
             4, 5, 6, 7,
             28, 29, 30, 31,
             36, 37, 38, 39,
             41, 42, 43,
             44, 45, 46, 47, 51,
             56, 59,
             68, 69, 70, 71,
             80, 92, 93, 94, 95,
             96, 97, 98, 99,
             100, 101, 102, 103,
             108, 109, 110, 111,
             124, 125, 126, 127],
}


import re

# Sorter selection. Stored in the config dict under a reserved key that can
# never collide with a rat token (rat keys are matched against file stems).
SORTER_CONFIG_KEY = "__sorter__"
DEFAULT_SORTER = "mountainsort5"
SUPPORTED_SORTERS = ("mountainsort5", "mountainsort4")


def resolve_sorter(config):
    """Return the configured sorter name, falling back to the default."""
    sorter = (config or {}).get(SORTER_CONFIG_KEY, DEFAULT_SORTER)
    if sorter not in SUPPORTED_SORTERS:
        print(f"Warning: unsupported sorter '{sorter}' in config; "
              f"using {DEFAULT_SORTER}. Supported: {', '.join(SUPPORTED_SORTERS)}.")
        sorter = DEFAULT_SORTER
    return sorter


# Global numeric sorting settings. Stored in the config dict under a reserved
# key. Maps the config-file key (upper case) -> (internal name, converter,
# default value).
SORTING_PARAMS_KEY = "__params__"
SORTING_PARAM_SPEC = {
    "FREQ_MIN": ("freq_min", float, 600.0),          # band-pass high-pass cutoff (Hz)
    "FREQ_MAX": ("freq_max", float, 8000.0),         # band-pass low-pass cutoff (Hz)
    "DETECT_THRESHOLD": ("detect_threshold", float, 5.0),  # spike detection threshold
    "DETECT_SIGN": ("detect_sign", int, 0),          # -1 neg, 0 both, 1 pos
    # Shared-noise patterns removed after the global median (shared_noise.py):
    # 0 = off (the global median only), 2 = recommended when interference reaches
    # the tetrodes with different gains.
    "SHARED_NOISE_COMPONENTS": ("shared_noise_components", int, 0),
    # Blank large artifacts before sorting (artifact_blanking.py): 0 = off.
    # ARTIFACT_K_SD / ARTIFACT_MIN_TETRODES / ARTIFACT_ABS_UV tune it.
    "ARTIFACT_BLANKING": ("artifact_blanking", int, 0),
    "ARTIFACT_K_SD": ("artifact_k_sd", float, 10.0),
    "ARTIFACT_MIN_TETRODES": ("artifact_min_tetrodes", int, 4),
    "ARTIFACT_ABS_UV": ("artifact_abs_uv", float, 1000.0),
}


def resolve_sorting_params(config):
    """Return the numeric sorting settings, filling in defaults for any
    keys not present in the config file."""
    stored = (config or {}).get(SORTING_PARAMS_KEY, {})
    return {name: stored.get(name, default)
            for (name, _conv, default) in SORTING_PARAM_SPEC.values()}


# 128 channels are wired as 32 tetrodes of 4: NT1..NT32, each with ch1..ch4.
# A token like "NT5ch3" maps to hardware channel (5-1)*4 + (3-1) = 18.
N_TETRODES = 32
CH_PER_TETRODE = 4
_NT_RE = re.compile(r"^nt(\d+)ch(\d+)$", re.IGNORECASE)


def nt_to_channel(tetrode, ch):
    """Map a 1-based NT tetrode / 1-based channel to a 0-based hardware id."""
    if not (1 <= tetrode <= N_TETRODES):
        raise ValueError(f"tetrode {tetrode} out of range 1..{N_TETRODES}")
    if not (1 <= ch <= CH_PER_TETRODE):
        raise ValueError(f"channel {ch} out of range 1..{CH_PER_TETRODE}")
    return (tetrode - 1) * CH_PER_TETRODE + (ch - 1)


def channel_to_nt(channel):
    """Inverse of nt_to_channel: 0-based hardware id -> (tetrode, ch), 1-based."""
    return channel // CH_PER_TETRODE + 1, channel % CH_PER_TETRODE + 1


def _parse_one_channel(token):
    """Parse a single token (plain int or NTxchY) into a 0-based channel id."""
    m = _NT_RE.match(token)
    if m:
        return nt_to_channel(int(m.group(1)), int(m.group(2)))
    return int(token)


def _parse_channel_list(raw_value):
    """
    Parse a space/comma separated list of channel ids into a list of ints.
    Each token may be a plain 0-based id (e.g. "18") or NT notation
    (e.g. "NT5ch3"). The two styles can be mixed.
    """
    if raw_value is None:
        return []
    tokens = raw_value.replace(",", " ").split()
    channels = []
    for tok in tokens:
        try:
            channels.append(_parse_one_channel(tok))
        except ValueError as e:
            print(f"Warning: ignoring invalid channel token '{tok}' in config ({e}).")
    return channels


# A whole-tetrode token: "NT5" or just "5" (1-based tetrode number).
_NT_TETRODE_RE = re.compile(r"^(?:nt)?(\d+)$", re.IGNORECASE)


def _parse_tetrode_token(token):
    """Parse a tetrode token ("NT5" or "5") into its four 0-based channel ids."""
    m = _NT_TETRODE_RE.match(token)
    if not m:
        raise ValueError(f"'{token}' is not a tetrode (expected NT<t> or <t>)")
    tetrode = int(m.group(1))
    if not (1 <= tetrode <= N_TETRODES):
        raise ValueError(f"tetrode {tetrode} out of range 1..{N_TETRODES}")
    base = (tetrode - 1) * CH_PER_TETRODE
    return [base + c for c in range(CH_PER_TETRODE)]


def _parse_tetrode_list(raw_value):
    """
    Parse a space/comma separated list of whole-tetrode tokens into the flat
    list of 0-based channel ids they cover. Each token is "NT<t>" or "<t>"
    (1-based tetrode number). Used for EEG tetrodes that are excluded from
    spike sorting entirely.
    """
    if raw_value is None:
        return []
    tokens = raw_value.replace(",", " ").split()
    channels = []
    for tok in tokens:
        try:
            channels.extend(_parse_tetrode_token(tok))
        except ValueError as e:
            print(f"Warning: ignoring invalid tetrode token '{tok}' in config ({e}).")
    return channels


# Sleep-scoring channels: one tetrode per role.
#   cortex -> NREM slow-wave/delta ; sr (stratum radiatum) -> REM theta ;
#   pyr (pyramidal) -> step 8's theta/delta ratio and step v's theta phase
#                      (sleep_role_column picks its channel for both).
SLEEP_ROLES = ("cortex", "sr", "pyr")


def _parse_sleep_channels(raw_value):
    """Parse ``cortex:NT28 sr:NT10 pyr:NT5`` (or plain tetrode numbers) into
    ``{'cortex': 28, 'sr': 10, 'pyr': 5}`` — 1-based tetrode numbers per role."""
    out = {}
    if not raw_value:
        return out
    for tok in raw_value.replace(",", " ").split():
        if ":" not in tok:
            print(f"Warning: ignoring sleep-channel token '{tok}' (want role:tetrode).")
            continue
        role, ch = tok.split(":", 1)
        role = role.strip().lower()
        m = _NT_TETRODE_RE.match(ch.strip())
        if role not in SLEEP_ROLES:
            print(f"Warning: unknown sleep-channel role '{role}' (use {SLEEP_ROLES}).")
        elif not m or not (1 <= int(m.group(1)) <= N_TETRODES):
            print(f"Warning: invalid tetrode '{ch}' for sleep role '{role}'.")
        else:
            out[role] = int(m.group(1))
    return out


def recording_belongs_to_rat(file_stem, rat_token):
    """True if a recording name starts with this rat's token.

    A plain startswith() is not enough: "rat10_hm_neurons_..." starts with
    "rat1" too, so Rat10..Rat19 would silently get Rat1's channel settings.
    The character right after the token must therefore not be a digit.

        recording_belongs_to_rat("Rat1_HM_20260101", "rat1")   -> True
        recording_belongs_to_rat("Rat10_HM_20260101", "rat1")  -> False
    """
    stem = file_stem.lower()
    if not stem.startswith(rat_token):
        return False
    next_char = stem[len(rat_token):len(rat_token) + 1]   # "" at the end of the name
    return not next_char.isdigit()


def resolve_sleep_channels(file_stem, config):
    """Return the ``{cortex, sr, pyr}`` sleep tetrodes for a recording (by rat), or {}."""
    for rat in sorted(config, key=len, reverse=True):
        if isinstance(config[rat], dict) and recording_belongs_to_rat(file_stem, rat):
            return dict(config[rat].get("sleep_channels", {}))
    return {}


def sleep_role_column(channel_map, sleep_channels, role, bad_channels=()):
    """The LFP column that stands for one sleep role's tetrode, or None.

    ``channel_map``    the LFP's columns, ``[{'index', 'ntrode', 'channel'}, ...]``
    ``sleep_channels`` ``{role: tetrode}`` from resolve_sleep_channels
    ``role``           "cortex", "sr" or "pyr"
    ``bad_channels``   hardware channel ids from BAD_CHANNELS_<RAT>

    The four channels of a tetrode carry nearly the same LFP, so one is enough:
    the lowest-numbered channel that is not bad. Step 8 (theta/delta ratio) and
    step v (theta phase) both use this, so they always pick the same channel.

    None when the role has no tetrode in the config, the tetrode is not in
    this LFP, or all of its channels are bad.
    """
    tetrode = (sleep_channels or {}).get(role)
    if tetrode is None:
        return None

    bad = set(int(c) for c in bad_channels)
    candidates = []                      # (channel number, LFP column)
    for position, entry in enumerate(channel_map or []):
        ntrode, channel = entry.get("ntrode"), entry.get("channel")
        if ntrode is None or channel is None or int(ntrode) != int(tetrode):
            continue
        hardware_id = (int(ntrode) - 1) * CH_PER_TETRODE + (int(channel) - 1)
        if hardware_id in bad:
            continue                     # a bad channel never stands for the tetrode
        candidates.append((int(channel), int(entry.get("index", position))))

    if not candidates:
        return None
    _channel, column = min(candidates)   # lowest channel number first
    return column


def load_sorting_config(config_path, quiet=False):
    """
    Read per-rat sorting settings from an hm_tracker_paths.txt style file.

    Recognised keys (RAT token is anything, e.g. RAT1, RAT2, MOUSEA):
        SORTER=mountainsort5             spike sorter for all rats
                                         (mountainsort5 or mountainsort4)
        FREQ_MIN=600                     band-pass high-pass cutoff (Hz)
        FREQ_MAX=8000                    band-pass low-pass cutoff (Hz)
        DETECT_THRESHOLD=5               spike detection threshold
        DETECT_SIGN=0                    -1 neg, 0 both, 1 pos
        SHARED_NOISE_COMPONENTS=0        shared-noise patterns removed after the
                                         global median (0 = off, 2 = recommended
                                         against interference; see shared_noise.py)
        ARTIFACT_BLANKING=0              1 = zero large artifacts before sorting
                                         (artifact_blanking.py); tuned with
                                         ARTIFACT_K_SD=10, ARTIFACT_MIN_TETRODES=4,
                                         ARTIFACT_ABS_UV=1000
        BAD_CHANNELS_<RAT>=0 1 2 3 ...   channels to interpolate
        REF_CHANNEL_<RAT>=64             single (or space separated) reference
                                         channel(s) for common_reference.
                                         If omitted, global median is used.
        EEG_TETRODES_<RAT>=NT5 17 ...    whole tetrodes ("NT<t>" or "<t>") used
                                         for EEG; their channels are dropped
                                         from the recording before sorting.

    Returns a dict like:
        { "rat1": {"bad_channels": [...], "ref_channels": [...],
                   "eeg_channels": [...]}, ... }
    Rat tokens are lowercased so they can be matched against the file stem.
    """
    config = {}
    if not config_path:
        return config
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"Sorting config not found at {config_path} — using built-in defaults.")
        return config

    def _entry(rat):
        return config.setdefault(
            rat, {"bad_channels": [], "ref_channels": [], "eeg_channels": [],
                  "sleep_channels": {}}
        )

    with open(config_path, "r", encoding="utf-8-sig") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip().upper()
            value = value.strip()
            if key == "SORTER":
                config[SORTER_CONFIG_KEY] = value.lower()
            elif key in SORTING_PARAM_SPEC:
                name, conv, default = SORTING_PARAM_SPEC[key]
                if value == "":
                    continue  # empty -> keep default
                try:
                    config.setdefault(SORTING_PARAMS_KEY, {})[name] = conv(value)
                except ValueError:
                    print(f"Warning: invalid value '{value}' for {key}; "
                          f"using default {default}.")
            elif key.startswith("BAD_CHANNELS_"):
                rat = key[len("BAD_CHANNELS_"):].lower()
                _entry(rat)["bad_channels"] = _parse_channel_list(value)
            elif key.startswith("REF_CHANNEL_"):
                rat = key[len("REF_CHANNEL_"):].lower()
                _entry(rat)["ref_channels"] = _parse_channel_list(value)
            elif key.startswith("EEG_TETRODES_"):
                rat = key[len("EEG_TETRODES_"):].lower()
                _entry(rat)["eeg_channels"] = _parse_tetrode_list(value)
            elif key.startswith("SLEEP_CHANNELS_"):
                rat = key[len("SLEEP_CHANNELS_"):].lower()
                _entry(rat)["sleep_channels"] = _parse_sleep_channels(value)

    # `quiet` for callers that only want the per-rat channel settings (the LFP
    # and EMG exports); announcing the sorter and its params there is noise,
    # since nothing is being sorted.
    rats = [k for k in config if not k.startswith("__")]
    if not quiet:
        if rats:
            print(f"Loaded sorting config for rats: {', '.join(sorted(rats))}")
        if SORTER_CONFIG_KEY in config:
            print(f"Sorter selected in config: {config[SORTER_CONFIG_KEY]}")
        if SORTING_PARAMS_KEY in config:
            print(f"Sorting params from config: {config[SORTING_PARAMS_KEY]}")
    return config


def resolve_rat_settings(file_stem, config):
    """
    Match a recording's file stem against the configured rats and return its
    bad channels, reference channels and EEG channels (channels belonging to
    EEG tetrodes, excluded from sorting). Falls back to DEFAULT_BAD_CHANNELS.
    """
    # Find the configured rat this recording belongs to. The reserved keys
    # ("__sorter__", "__params__") never match a recording name.
    matched = None
    for rat in sorted(config, key=len, reverse=True):
        if recording_belongs_to_rat(file_stem, rat):
            matched = rat
            break

    if matched is not None:
        settings = config[matched]
        bad_channels = list(settings.get("bad_channels", []))
        ref_channels = list(settings.get("ref_channels", []))
        eeg_channels = list(settings.get("eeg_channels", []))
        eeg_note = ""
        if eeg_channels:
            eeg_note = f", {len(eeg_channels)} EEG channel(s) excluded"
        print(f"Using config for '{matched}': "
              f"{len(bad_channels)} bad channel(s), "
              f"ref={ref_channels if ref_channels else 'global median'}"
              f"{eeg_note}")
        return bad_channels, ref_channels, eeg_channels

    # No config entry: fall back to built-in defaults (bad channels only).
    for rat, channels in DEFAULT_BAD_CHANNELS.items():
        if recording_belongs_to_rat(file_stem, rat):
            print(f"No config entry for '{rat}'; using built-in default bad channels.")
            return list(channels), [], []

    return [], [], []

import probeinterface as pi
import spikeinterface.full as si
import spikeinterface.preprocessing as spre
import argparse

# Ensure the Trodes extractor is available
try:
    from readTrodesExtractedDataFile3 import readTrodesExtractedDataFile, trodesBinaryLayout
except ImportError:
    print("Warning: 'readTrodesExtractedDataFile3.py' not found. Please ensure it is in the directory or PYTHONPATH.")
from trodes_rec import find_rec_files, open_rec, SPLICED_GAPS  # noqa: E402  (.rec reader; needed for step 7)
from shared_noise import remove_shared_noise_recording  # noqa: E402

# machine.py (src/tools) fits the number of worker processes to this computer.
sys.path.append(str(Path(__file__).resolve().parent.parent / "tools"))
import machine  # noqa: E402
import sleep_ip  # noqa: E402  (empties a sleep ip folder once its data is in the op folder)

LAST_SPLICED_GAPS = []   # set by open_raw_recording; see spliced_gaps.json


# Post-sorting analysis (analyzer, metrics, quality-check labels, Phy export,
# Phy auto-curation) lives in sorter_common.py. QUALITY_CHECK_THRESHOLDS /
# label_units_quality_check are re-exported here for backwards-compatibility.
from sorter_common import (  # noqa: E402
    QUALITY_CHECK_THRESHOLDS,
    label_units_quality_check,
    analyze_and_export,
    attach_probe,
    recurate_sorted_exports,
)


# ---------------------------------------------------------------------------
#   Grouping split recordings of the SAME phase so they sort as one recording.
#
#   When the acquisition PC crashes/restarts, one phase is written as several
#   .rec files (..._post + ..._post2 / ..._post_part2). Those are one continuous
#   recording, so they are concatenated in acquisition-time order and sorted once
#   — while pre / task / post stay separate. Mirrors scan_drive's phase logic.
# ---------------------------------------------------------------------------
_PHASE_KEYS = (("post", "post"), ("maze", "task"), ("mazs", "task"),
               ("awake", "task"), ("hab", "task"), ("pre", "pre"))
_REC_TS_RE = re.compile(r"(\d{8})_(\d{6})")            # (date, time) from the Trodes name
_RAT_ID_RE = re.compile(r"[Rr]at\s*_?(\d+)")


def _recording_name(dat_file):
    """The Trodes recording name for a .rec (its stem) or a *_group0.dat (its .raw
    parent folder, e.g. 'Rat5_..._090955_post.raw' -> 'Rat5_..._090955_post')."""
    if Path(dat_file).suffix.lower() == ".rec":
        return Path(dat_file).stem
    parent = Path(dat_file).parent.name
    return parent[:-4] if parent.lower().endswith(".raw") else Path(dat_file).stem


def _classify_phase(name):
    n = name.lower()
    for key, phase in _PHASE_KEYS:
        if key in n:
            return phase
    return None


def _phase_group_key(dat_file):
    """(rat, date, phase): the split parts of one phase share this key."""
    name = _recording_name(dat_file)
    rat = _RAT_ID_RE.search(name)
    ts = _REC_TS_RE.search(name)
    return (rat.group(1) if rat else None,
            ts.group(1) if ts else None,
            _classify_phase(name))


def _acq_time(dat_file):
    """HHMMSS acquisition time for ordering split parts; falls back to the name."""
    ts = _REC_TS_RE.search(_recording_name(dat_file))
    return ts.group(2) if ts else _recording_name(dat_file)


def group_split_recordings(dat_files):
    """Group *_group0.dat files that are split parts of the same (rat, date, phase)
    into one sort job, ordered by acquisition time. A file with no recognizable
    phase, or the only part of its phase, comes back as a singleton — so a session
    that was never split behaves exactly as before."""
    buckets = {}
    order = []
    for f in dat_files:
        k = _phase_group_key(f)
        if k not in buckets:
            buckets[k] = []
            order.append(k)
        buckets[k].append(f)
    groups = []
    for k in order:
        rat, date, phase = k
        files = buckets[k]
        if phase is None or len(files) == 1:
            groups.extend([f] for f in files)          # unchanged: one sort per file
        else:
            groups.append(sorted(files, key=_acq_time))  # concatenate these parts
    return groups


# ---------------------------------------------------------------------------
#   Protecting manual Phy curation.
#
#   A finished sort leaves <recording>_<sorter>_sorting_output/phy_export/.
#   After you curate it in Phy (merge / split / good-mua-noise labels), that
#   folder holds hours of manual work that cannot be regenerated. Step 7 used to
#   delete the whole output folder before re-sorting, which silently threw that
#   work away. The helpers below make step 7 skip sorted recordings by default,
#   and keep a backup of phy_export when a re-sort is explicitly requested.
#   Their Phy export is still auto-curated again at the end of step 7, which
#   replaces its curation (recurate_sorted_exports; AUTO_CURATE_REDO=0 keeps it).
# ---------------------------------------------------------------------------
def sorting_output_dir(first_path, output_parent, sorter_name):
    """The output folder of one sort job: <recording>_<sorter>_sorting_output.

    A .rec gets the stem its raw export used to have ('<recording>.raw_group0'),
    so the folder name is the same whichever source the session was sorted from.
    """
    first_path = Path(first_path)
    if first_path.suffix.lower() == ".rec":
        file_stem = f"{first_path.stem}.raw_group0"
    else:
        file_stem = first_path.stem
    return Path(output_parent) / f"{file_stem}_{sorter_name}_sorting_output"


def has_phy_export(output_dir):
    """True when this sort finished and produced a Phy folder (maybe curated)."""
    params_file = Path(output_dir) / "phy_export" / "params.py"
    return params_file.exists()


def back_up_phy_export(output_dir):
    """Move phy_export/ into a dated backup folder next to output_dir and delete
    the rest of output_dir. Returns the backup folder.

    Why only phy_export? It is small and holds the manual curation, which cannot
    be recreated. processed_binary/ is huge (~27 GiB per recording hour) but is
    rebuilt by the new sort at the SAME path, so the backed-up params.py
    (dat_path -> <output_dir>/processed_binary/...) keeps working afterwards.
    Copying it would double the disk use and can fill the drive.
    """
    output_dir = Path(output_dir)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = output_dir.with_name(f"{output_dir.name}.backup_{timestamp}")
    backup_dir.mkdir()

    # A rename inside one drive is instant and copies no data.
    (output_dir / "phy_export").rename(backup_dir / "phy_export")

    # The rest of output_dir is regenerated by the new sort - except a complete
    # processed_binary/ made with today's settings, which the caller uses again
    # (process_single_file); it is checked and, if not usable, deleted there.
    return backup_dir


def _flag_is_on(value):
    """Read a yes/no setting such as RESORT=1 from the config / environment.

    Written out on purpose: "0" is a non-empty string, so a plain truth test
    would treat RESORT=0 as "on".
    """
    return str(value or "").strip().lower() in ("1", "true", "yes", "on")


# ---------------------------------------------------------------------------
#   Building the preprocessed recording (sorting steps 2-5).
#
#   Split into small functions so that the SAME code serves two callers:
#     - process_single_file()   when a recording is sorted;
#     - processed_binary_tool   when a deleted processed_binary/ is rebuilt
#                               from the .rec (it must match the original).
# ---------------------------------------------------------------------------

# How processed_binary/ is written. Shared by sorting and the rebuild tool:
# a different chunk size would change the filter edges very slightly.
# The number of worker processes is NOT in here: it follows the computer (see
# save_processed_binary) and does not change the result.
PROCESSED_BINARY_SAVE_KWARGS = dict(
    format='binary',
    overwrite=True,
    chunk_duration="1s",
    progress_bar=True,
)

# Name of the small table in which the shared-noise step notes, per 1 s block,
# what it removed (shared_noise.start_strengths_file). Only for the log line
# after the write; deleted once that line is printed.
SHARED_NOISE_STRENGTHS_FILE = "shared_noise_strengths.npy"


def read_from_files(recording):
    """True when every part of the recording is read from files on disk.

    Only such a recording can be given to worker processes: each worker opens
    the files itself. A recording that holds its samples in memory (the fallback
    for a .dat with an unexpected layout, see open_raw_recording) would be copied
    whole into every worker - with n_jobs > 1 that is what used to crash on
    Windows.
    """
    try:
        return bool(recording.check_serializability("json"))
    except Exception:
        return False            # cannot tell: stay on the safe side


def processed_binary_jobs(recording):
    """Worker processes that write processed_binary/ (at least 1).

    PREPROCESS_JOBS from the config file when it is a number (1 = one worker, as
    it always was), else as many as fit this computer (src/tools/machine.py).
    """
    if not read_from_files(recording):
        print("This recording is held in memory, not read from files: 1 worker.")
        return 1
    return machine.setting_n_jobs("PREPROCESS_JOBS") or machine.step_n_jobs()


def save_processed_binary(recording, folder):
    """Step 5, the slow part: compute the preprocessed recording, write it to
    ``folder`` and return the saved recording.

    The work is split into 1 s chunks. With several worker processes the chunks
    are computed side by side; which process computes a chunk does not change
    its samples, so the file is the same for any number of workers.

    Should the worker processes fail, the write starts again with one worker:
    slower, but the sort still gets done.
    """
    n_jobs = processed_binary_jobs(recording)
    print(f"Writing {Path(folder).name}/ with {n_jobs} worker process(es) (n_jobs).")
    try:
        return recording.save(folder=folder, n_jobs=n_jobs, **PROCESSED_BINARY_SAVE_KWARGS)
    except Exception as error:
        if n_jobs == 1:
            raise                                   # nothing slower to fall back to
        print(f"WARNING: writing with {n_jobs} worker processes failed ({error!r}).")
        print("Starting again with 1 worker. PREPROCESS_JOBS=1 in hm_tracker_paths.txt "
              "makes that the rule.")
        shutil.rmtree(folder, ignore_errors=True)   # the half-written file
        return recording.save(folder=folder, n_jobs=1, **PROCESSED_BINARY_SAVE_KWARGS)


def open_raw_recording(paths, fs=30000.0, gain=0.195, offset=0.0):
    """Steps 2-3: one lazy recording of the raw data, split parts concatenated.

    `paths` are .rec files (or old *_group0.dat raw exports) of ONE phase, in
    acquisition order.
    """
    # 2. LOAD DATA (concatenate split parts of the phase, in acquisition order)
    #
    # Read straight from the files, never into RAM: 128 channels of int16 at 30 kHz
    # is ~27 GiB an hour, and a 5.5 h phase is ~144 GiB, so np.fromfile +
    # np.concatenate could not allocate.
    #
    # It has to be a file-backed extractor rather than NumpyRecording wrapping a
    # memmap. NumpyRecording keeps the array in its _kwargs, and SpikeInterface
    # clones a recording (set_probe, preprocessing, ...) with deepcopy of those
    # kwargs — which reads the whole memmap back into memory. BinaryRecording
    # stores only the path and offset, so cloning stays free. A .rec is read the
    # same lazy way by trodes_rec.open_rec (identical samples to the raw export).
    paths = [Path(p) for p in paths]
    print("Opening data..." if len(paths) == 1
          else f"Opening {len(paths)} split parts of this phase:")
    layouts = [None if p.suffix.lower() == ".rec" else trodesBinaryLayout(str(p))
               for p in paths]

    recs = []
    for p, lay in zip(paths, layouts):
        if p.suffix.lower() == ".rec":
            r = open_rec(p)
            n_samp, n_ch = r.get_num_samples(), r.get_num_channels()
            recs.append(r)
        elif lay is None:
            # Unexpected record layout: fall back to the structured reader. Costly
            # in memory, but correct for files this code cannot map flatly.
            v = readTrodesExtractedDataFile(str(p), memmap=True)['data']['voltage']
            n_samp, n_ch = v.shape[0], v.shape[1]
            recs.append(si.NumpyRecording(traces_list=[v], sampling_frequency=fs))
        else:
            n_samp, n_ch = lay['n_samples'], lay['n_channels']
            recs.append(si.read_binary(
                str(p), sampling_frequency=fs, dtype=lay['dtype'],
                num_channels=n_ch, file_offset=lay['offset'], time_axis=0))
        if len(paths) > 1:
            print(f"  + {_recording_name(p)}  ({n_samp} samples)")

    total_samples = sum(r.get_num_samples() for r in recs)
    n_ch = recs[0].get_num_channels()

    # Gaps the .rec reader spliced shut, on the concatenated output's sample axis
    # (written to <sorting_output>/spliced_gaps.json by process_single_file).
    global LAST_SPLICED_GAPS
    LAST_SPLICED_GAPS = []
    part_start = 0
    for p, r in zip(paths, recs):
        for gap in SPLICED_GAPS.get(str(p), []):
            LAST_SPLICED_GAPS.append(dict(gap, file=p.name,
                                          output_sample=gap["output_sample"] + part_start))
        part_start += r.get_num_samples()
    print(f"  = {total_samples} samples total ({total_samples / fs / 60:.1f} min, "
          f"{total_samples * n_ch * 2 / 2**30:.1f} GiB on disk)")

    # 3. CREATE SPIKEINTERFACE RECORDING
    print("Creating recording object...")
    # Lazy time-concatenation: one continuous segment spanning the parts, without
    # ever materialising them. Equivalent to the old np.concatenate, minus the RAM.
    rec = recs[0] if len(recs) == 1 else si.concatenate_recordings(recs)
    rec.set_channel_gains(gain)
    rec.set_channel_offsets(offset)
    return rec


def attach_tetrode_probe(rec):
    """Step 4: the 8x4 tetrode grid geometry + one 'group' per tetrode.

    Channel id ``c`` sits on tetrode ``c // 4`` (NT``c//4 + 1``), contact
    ``c % 4``. A full recording has ids 0..127 in that order; a .rec saved with
    only some tetrodes (e.g. Jacky_tetrodes, see trodes_rec.open_rec) has only
    those tetrodes' ids, so only they get contacts."""
    # 4. CUSTOM PROBE GEOMETRY (8x4 Tetrode Grid)
    print("Configuring probe geometry...")
    cols = 4
    inter_tetrode_spacing = 250.0
    diamond_offsets = np.array([[0, 10], [10, 0], [0, -10], [-10, 0]])

    all_positions, all_device_indices, group_ids = [], [], []
    for column, cid in enumerate(int(c) for c in rec.get_channel_ids()):
        tetrode_idx, local_idx = divmod(cid, CH_PER_TETRODE)
        x_center = (tetrode_idx % cols) * inter_tetrode_spacing
        y_center = (tetrode_idx // cols) * inter_tetrode_spacing
        all_positions.append([x_center + diamond_offsets[local_idx, 0],
                              y_center + diamond_offsets[local_idx, 1]])
        all_device_indices.append(column)
        group_ids.append(tetrode_idx)

    probe = pi.Probe(ndim=2, si_units='um')
    probe.set_contacts(positions=all_positions, shapes='circle', shape_params={'radius': 5})
    probe.set_device_channel_indices(all_device_indices)

    rec = attach_probe(rec, probe)      # works on SpikeInterface 0.104 and 0.105+
    rec.set_property("group", group_ids)
    print(f"Probe attached. Total Groups: {len(np.unique(group_ids))}")
    return rec


def preprocess_for_sorting(rec, bad_channel_ids=None, ref_channels=None,
                           eeg_channel_ids=None, freq_min=600.0, freq_max=8000.0,
                           shared_noise_components=0, shared_noise_file=None):
    """Steps 4.1-5: drop EEG tetrodes -> band-pass -> interpolate bad channels
    -> optional single-channel reference -> global median reference
    -> optional shared-noise removal (shared_noise_components > 0).
    Returns the lazy preprocessed recording (nothing is written yet).

    ``shared_noise_file``: where the shared-noise step notes what it removed, so
    that its summary line also works when worker processes write the recording
    (see shared_noise.start_strengths_file). None = no such file."""
    # 4.1. Drop EEG tetrode channels — they are not spike-sorted.
    eeg_channel_ids = list(eeg_channel_ids) if eeg_channel_ids else []
    if eeg_channel_ids:
        present = set(rec.get_channel_ids().tolist())
        to_remove = [c for c in eeg_channel_ids if c in present]
        if to_remove:
            n_tetrodes = len(set((c // CH_PER_TETRODE) for c in to_remove))
            print(f"Excluding {len(to_remove)} EEG channel(s) "
                  f"({n_tetrodes} tetrode(s)) from sorting: {sorted(to_remove)}")
            rec = rec.remove_channels(remove_channel_ids=to_remove)
            print(f"Remaining channels: {rec.get_num_channels()}, "
                  f"groups: {len(np.unique(rec.get_property('group')))}")
        # Don't interpolate/reference against channels we just removed.
        excluded = set(eeg_channel_ids)
        bad_channel_ids = [c for c in (bad_channel_ids or []) if c not in excluded]
        ref_channels = [c for c in (ref_channels or []) if c not in excluded]

    # 5. PREPROCESSING
    print("Preprocessing and saving binary...")

    # 5.1. Bandpass filter
    print(f"Bandpass filter: {freq_min}-{freq_max} Hz")
    rec_filtered = spre.bandpass_filter(rec, freq_min=freq_min, freq_max=freq_max)

    # 5.2. Bad Channel Detection (per-rat list from hm_tracker_paths.txt)
    bad_channel_ids = list(bad_channel_ids) if bad_channel_ids else []
    ref_channels = list(ref_channels) if ref_channels else []

    # 5.3. Bad Channel Interpolation
    if bad_channel_ids:
        print(f"Interpolating {len(bad_channel_ids)} bad channels (50 µm radius)...")
        rec_interpolated = spre.interpolate_bad_channels(
            rec_filtered,
            bad_channel_ids=bad_channel_ids
        )
    else:
        print("No bad channels configured for this rat — skipping interpolation.")
        rec_interpolated = rec_filtered

    # 5.4. Common Reference
    #   - If ref channel(s) are configured for this rat, first reference
    #     against them ('single').
    #   - Then always apply a global median common average reference.
    if ref_channels:
        print(f"Referencing against channel(s) {ref_channels}, then global median.")
        rec_ref = spre.common_reference(
            rec_interpolated,
            reference='single',
            ref_channel_ids=ref_channels,
        )
    else:
        rec_ref = rec_interpolated
    rec_cmr = spre.common_reference(rec_ref, reference='global', operator='median')

    # 5.4b. Shared noise the reference cannot remove (SHARED_NOISE_COMPONENTS).
    #   A reference subtracts one waveform with gain 1 from every channel. Noise
    #   that reaches the tetrodes with different gains survives it; this removes
    #   up to that many such patterns per 1 s block. Off (0) by default.
    if shared_noise_components and shared_noise_components > 0:
        print(f"Removing up to {shared_noise_components} shared-noise pattern(s) "
              f"per 1 s block (after the global median).")
        rec_cmr = remove_shared_noise_recording(
            rec_cmr, max_components=shared_noise_components,
            strengths_file=shared_noise_file)

    # 5.5. No manual whitening here — MountainSort does its own whitening
    #      (para['whiten']=True in process_single_file), so whitening twice
    #      would be wrong.
    return rec_cmr


def build_preprocessed_recording(paths, bad_channel_ids=None, ref_channels=None,
                                 eeg_channel_ids=None, freq_min=600.0, freq_max=8000.0,
                                 fs=30000.0, gain=0.195, offset=0.0,
                                 shared_noise_components=0, shared_noise_file=None):
    """Steps 2-5 in one call: raw files -> probe -> preprocessed recording."""
    rec = open_raw_recording(paths, fs=fs, gain=gain, offset=offset)
    rec = attach_tetrode_probe(rec)
    return preprocess_for_sorting(rec, bad_channel_ids=bad_channel_ids,
                                  ref_channels=ref_channels,
                                  eeg_channel_ids=eeg_channel_ids,
                                  freq_min=freq_min, freq_max=freq_max,
                                  shared_noise_components=shared_noise_components,
                                  shared_noise_file=shared_noise_file)


# ---------------------------------------------------------------------------
#   Using processed_binary/ again after an interrupted run.
#
#   Writing processed_binary/ is the first long part of a sort. When a run is
#   stopped after it (during the sorting, say), the next run does not have to
#   write it again - if it is COMPLETE and was made with the SAME settings.
#   A small note inside the folder says so. It is written only after the last
#   sample is on disk, so a half-written folder never has one.
# ---------------------------------------------------------------------------
PROCESSED_BINARY_NOTE = "write_complete.json"


def processed_binary_recipe(paths, bad_channel_ids, ref_channels, eeg_channel_ids,
                            freq_min, freq_max, fs, gain, offset, shared_noise_components):
    """Everything that decides the samples in processed_binary/, as plain data.

    Two runs with the same recipe write the same file. The raw files are named
    with their size, so a recording that was copied again or cut is noticed.
    """
    return dict(
        raw_files=[[Path(p).name, Path(p).stat().st_size] for p in paths],
        bad_channel_ids=sorted(int(c) for c in (bad_channel_ids or [])),
        ref_channels=sorted(int(c) for c in (ref_channels or [])),
        eeg_channel_ids=sorted(int(c) for c in (eeg_channel_ids or [])),
        freq_min=float(freq_min), freq_max=float(freq_max),
        fs=float(fs), gain=float(gain), offset=float(offset),
        shared_noise_components=int(shared_noise_components or 0),
        chunk_duration=PROCESSED_BINARY_SAVE_KWARGS["chunk_duration"],
    )


def note_processed_binary_complete(folder, recipe, recording, shared_noise_summary=None):
    """Write the note: processed_binary/ is complete, and this is how it was made."""
    # num_bytes: the size the file must have; sleep_ip.py compares it with the
    # disk before it deletes the raw data.
    num_bytes = (int(recording.get_num_samples()) * int(recording.get_num_channels())
                 * np.dtype(recording.get_dtype()).itemsize)
    note = dict(recipe=recipe, num_samples=int(recording.get_num_samples()),
                num_channels=int(recording.get_num_channels()), num_bytes=num_bytes,
                shared_noise_summary=shared_noise_summary)
    (Path(folder) / PROCESSED_BINARY_NOTE).write_text(json.dumps(note, indent=1))


def load_complete_processed_binary(folder, recipe):
    """The saved recording in ``folder`` when it can be used again, else None.

    It can be used again when its note is there (the write finished), the recipe
    in the note is today's recipe, and the file still has every sample.
    ``recipe=None`` skips the recipe check: for a recording whose raw data is
    gone, so that there is nothing to make a new processed_binary/ from.
    Returns ``(recording, note)`` or ``(None, why not)``.
    """
    note_file = Path(folder) / PROCESSED_BINARY_NOTE
    if not note_file.exists():
        return None, "it was not written to the end"
    try:
        note = json.loads(note_file.read_text())
        if recipe is not None and note["recipe"] != recipe:
            changed = [k for k in recipe if note["recipe"].get(k) != recipe[k]]
            return None, f"the settings changed since ({', '.join(changed)})"
        recording = si.load(folder)
        if (recording.get_num_samples() != note["num_samples"]
                or recording.get_num_channels() != note["num_channels"]):
            return None, "the file does not have the samples its note says"
        # the note counts the samples; the file on disk must really hold them
        on_disk = sum(f.stat().st_size for f in Path(folder).glob("*.raw"))
        expected = (note["num_samples"] * note["num_channels"]
                    * np.dtype(recording.get_dtype()).itemsize)
        if on_disk != expected:
            return None, "the file on disk is not complete"
    except Exception as error:
        return None, f"it could not be read ({error!r})"
    return recording, note


def keep_only_processed_binary(output_dir):
    """Delete the leftovers of an unfinished run, except processed_binary/ and
    spliced_gaps.json (which belongs to it)."""
    for item in Path(output_dir).iterdir():
        if item.name in ("processed_binary", "spliced_gaps.json"):
            continue
        if item.is_dir():
            shutil.rmtree(item, ignore_errors=True)
        else:
            item.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
#   Sorting the tetrodes (step 6). Every tetrode is sorted on its own, so
#   several can be sorted side by side.
# ---------------------------------------------------------------------------

# RAM one MountainSort4 job is expected to need. MountainSort4 keeps the
# tetrode's samples in a temporary file on disk, not in RAM, so this is a
# rule of thumb for its events and clustering.
MS4_GB_PER_SORT = 4.0
# Free disk space never handed out to the sorter's temporary files.
SORT_KEEP_FREE_GB = 20.0


def one_tetrode_gb(recording):
    """Size of ONE tetrode of the recording as float32, in GB.

    That is what a sort of one tetrode has to hold: MountainSort4 writes it to
    a temporary file (ms4_temp/.../timeseries.hdf5), MountainSort5 loads it
    into RAM.
    """
    channels = 4
    return recording.get_num_samples() * channels * 4 / 2 ** 30


def sorter_jobs(recording, sorter_name, temp_folder):
    """How many tetrodes are sorted side by side (at least 1).

    SORT_JOBS from the config file when it is a number (1 = one after the other,
    as it always was). Otherwise the smallest of:
      - the tetrodes there are;
      - the cores (src/tools/machine.py);
      - what fits in half the RAM;
      - MountainSort4 only: what fits on the disk of its temporary files.
    """
    n_tetrodes = len(np.unique(recording.get_property("group")))
    forced = machine.setting_n_jobs("SORT_JOBS")
    if forced:
        return min(forced, n_tetrodes)

    tetrode_gb = one_tetrode_gb(recording)
    if sorter_name == "mountainsort4":
        gb_per_sort = MS4_GB_PER_SORT
        # the temporary file of each sort, with half as much again to be safe
        free_gb = shutil.disk_usage(temp_folder).free / 2 ** 30
        by_disk = int((free_gb - SORT_KEEP_FREE_GB) / (1.5 * tetrode_gb))
    else:
        gb_per_sort = max(2.0 * tetrode_gb, 2.0)     # the samples in RAM, and a working copy
        by_disk = n_tetrodes                         # no large temporary files
    by_machine = machine.step_n_jobs(gb_per_worker=gb_per_sort)
    return max(1, min(n_tetrodes, by_machine, by_disk))


def sort_tetrodes(recording, sorter_name, sorter_params, work_folder):
    """Step 6: sort every tetrode of ``recording`` and return the joined sorting.

    Each tetrode is a job of its own, so its result does not depend on how many
    are sorted at the same time. Should sorting side by side fail, the tetrodes
    are sorted again one after the other.
    """
    n_jobs = sorter_jobs(recording, sorter_name, work_folder.parent)
    print(f"Starting sorting using {sorter_name}: {n_jobs} tetrode(s) at a time "
          f"(SORT_JOBS).")

    def run(engine, engine_kwargs):
        if work_folder.exists():
            shutil.rmtree(work_folder)
        return si.run_sorter_by_property(
            sorter_name=sorter_name,
            recording=recording,
            grouping_property='group',
            folder=work_folder,
            verbose=True,
            engine=engine,
            engine_kwargs=engine_kwargs,
            **sorter_params
        )

    if n_jobs == 1:
        return run("loop", {})
    try:
        # Plain Python worker processes, started the same way ("spawn") on Windows,
        # macOS and Linux. NOT joblib/loky: MountainSort4 starts processes of its
        # own (through dask), and inside a loky worker that fails with
        # "'Process' object has no attribute 'env'".
        import multiprocessing
        return run("processpoolexecutor", {"max_workers": n_jobs,
                                           "mp_context": multiprocessing.get_context("spawn")})
    except Exception as error:
        print(f"WARNING: sorting {n_jobs} tetrodes at a time failed ({error!r}).")
        print("Sorting them again one after the other. SORT_JOBS=1 in "
              "hm_tracker_paths.txt makes that the rule.")
        return run("loop", {})


def process_single_file(file_path, output_parent, fs=30000.0, gain=0.195, offset=0.0, n_jobs=4,
                        bad_channel_ids=None, ref_channels=None, eeg_channel_ids=None,
                        sorter_name=DEFAULT_SORTER, sorting_params=None,
                        clear_raw_folder=None):
    """
    Runs the spike sorting pipeline on a single .dat file.
    Plotting is disabled, progress bars are enabled for all computations.
    All intermediate files are deleted at the end, leaving only phy_export.

    clear_raw_folder: the ip folder the raw data is in. When given, it is emptied
    as soon as processed_binary/ is complete - if it is a sleep folder whose LFP
    is in the NWB (the rules are in src/tools/sleep_ip.py). None = never.
    """
    # `file_path` may be a single .dat, or a list of split parts of one phase to
    # concatenate in time. Parts are pre-ordered by the caller (acquisition time).
    paths = [Path(p) for p in (file_path if isinstance(file_path, (list, tuple)) else [file_path])]
    output_dir = sorting_output_dir(paths[0], output_parent, sorter_name)
    file_stem = output_dir.name[:-len(f"_{sorter_name}_sorting_output")]

    # Resolve numeric sorting settings (band-pass cutoffs, detection params),
    # falling back to the built-in defaults for anything not supplied.
    if sorting_params is None:
        sorting_params = resolve_sorting_params(None)
    freq_min = sorting_params.get('freq_min', 600.0)
    freq_max = sorting_params.get('freq_max', 8000.0)
    shared_noise_components = sorting_params.get('shared_noise_components', 0)

    # The raw data can be gone: a sleep ip folder is emptied once its
    # processed_binary/ is complete. The sort then goes on from that folder.
    if not all(p.exists() for p in paths):
        finish_sort_from_processed_binary(output_dir, sorter_name, sorting_params, n_jobs)
        return

    # 1. SETUP PATHS
    # An existing output folder is one of two things:
    #   - a FINISHED sort (it has phy_export/): it may hold manual Phy curation,
    #     so phy_export/ is backed up, never deleted;
    #   - leftovers of a run that stopped before export: wiped - except a
    #     COMPLETE processed_binary/ made with today's settings, which is used
    #     again instead of being written a second time.
    processed_folder = output_dir / 'processed_binary'
    recipe = processed_binary_recipe(
        paths, bad_channel_ids, ref_channels, eeg_channel_ids, freq_min, freq_max,
        fs, gain, offset, shared_noise_components)
    rec_saved = None                      # the processed_binary/ of an earlier run, if usable
    if output_dir.exists():
        if has_phy_export(output_dir):
            backup_dir = back_up_phy_export(output_dir)
            print(f"Previous phy_export kept in: {backup_dir}")
        if processed_folder.exists():
            rec_saved, note = load_complete_processed_binary(processed_folder, recipe)
            if rec_saved is None:
                print(f"processed_binary/ of an unfinished run is not used again: {note}.")
        if rec_saved is None and output_dir.exists():
            print(f"Cleaning leftovers of an unfinished run: {output_dir}")
            shutil.rmtree(output_dir, ignore_errors=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n--- Processing {file_stem} ---")
    print(f"Output folder: {output_dir}")

    if rec_saved is not None:
        # An earlier run wrote processed_binary/ to the end, with these settings.
        print(f"Using the processed_binary/ of an earlier, unfinished run again "
              f"({rec_saved.get_num_samples()} samples, {rec_saved.get_num_channels()} channels); "
              f"it is not written a second time. Delete the folder to have it rebuilt.")
        keep_only_processed_binary(output_dir)
        if note.get("shared_noise_summary"):
            print(note["shared_noise_summary"])
    else:
        # 2-5. Load the raw data, attach the tetrode probe and preprocess it.
        #      The same function rebuilds processed_binary/ later
        #      (processed_binary_tool.py --restore), so both stay identical.
        rec_preprocessed = build_preprocessed_recording(
            paths, bad_channel_ids=bad_channel_ids, ref_channels=ref_channels,
            eeg_channel_ids=eeg_channel_ids, freq_min=freq_min, freq_max=freq_max,
            fs=fs, gain=gain, offset=offset,
            shared_noise_components=shared_noise_components,
            shared_noise_file=output_dir / SHARED_NOISE_STRENGTHS_FILE)

        # Record where sample/fs stops matching the Trodes clock (spliced gaps).
        with open(output_dir / "spliced_gaps.json", "w") as fh:
            json.dump(dict(sampling_frequency=fs, gaps=LAST_SPLICED_GAPS), fh, indent=1)
        if LAST_SPLICED_GAPS:
            lost = sum(g["missing_samples"] for g in LAST_SPLICED_GAPS) / fs
            print(f"WARNING: {len(LAST_SPLICED_GAPS)} spliced gap(s) — spike times after them "
                  f"are off the behaviour clock by up to {lost:+.3f} s (see spliced_gaps.json)")

        rec_saved = save_processed_binary(rec_preprocessed, processed_folder)
        summary = None
        if hasattr(rec_preprocessed, "removed_summary"):
            summary = rec_preprocessed.removed_summary()  # how much shared noise this recording had
            print(summary)
        # Let go of the raw files: from here on only processed_binary/ is read,
        # and Windows cannot delete a file that is still open.
        rec_preprocessed = None
        gc.collect()
        # The table behind that line has done its job (it is not there when the
        # shared-noise step is off).
        (output_dir / SHARED_NOISE_STRENGTHS_FILE).unlink(missing_ok=True)
        # Only now is processed_binary/ complete: note it, so that a run that stops
        # after this point does not have to write it again.
        note_processed_binary_complete(processed_folder, recipe, rec_saved, summary)

    # The raw data has done its job for the sorter. A sleep ip folder is emptied
    # now, before the long sorting, so the disk is free for the next recording.
    if clear_raw_folder is not None:
        sleep_ip.empty_if_ready(clear_raw_folder, output_parent)

    # 6-10. Sort, analyse, export to Phy.
    sort_and_export(rec_saved, output_dir, file_stem, sorter_name, sorting_params, n_jobs)


def sort_and_export(rec_saved, output_dir, file_stem, sorter_name, sorting_params, n_jobs):
    """Steps 6-10 of a sort job: everything after processed_binary/ is on disk.

    rec_saved is the recording loaded from processed_binary/; the raw data is
    not read here any more.
    """
    output_dir = Path(output_dir)

    # 6. SPIKE SORTING (MountainSort4 / MountainSort5, selected via config)
    win_temp = output_dir / "ms4_temp"
    win_temp.mkdir(exist_ok=True)
    os.environ['TEMPDIR'] = str(win_temp)

    para = si.get_default_sorter_params(sorter_name)
    # We've already band-pass filtered above, so let the sorter skip filtering
    # but still do its own whitening. Detect both spike polarities.
    para['filter'] = False
    para['whiten'] = True
    para['detect_sign'] = sorting_params.get('detect_sign', 0)
    para['detect_threshold'] = sorting_params.get('detect_threshold', 5.0)
    if sorter_name == 'mountainsort5':
        # scheme '2' is MS5's recommended multi-pass clustering scheme.
        para['scheme'] = '2'

    # 5.6. Large artifacts -> zeros (ARTIFACT_BLANKING=1). Only the sorter sees the
    #      blanked recording; waveforms and Phy read processed_binary/ as it is.
    rec_sort = rec_saved
    if sorting_params.get('artifact_blanking'):
        from artifact_blanking import blank_recording
        rec_sort = blank_recording(
            rec_saved, output_dir / 'processed_binary',
            k_sd=sorting_params.get('artifact_k_sd', 10.0),
            min_tetrodes=sorting_params.get('artifact_min_tetrodes', 4),
            abs_uv=sorting_params.get('artifact_abs_uv', 1000.0))

    sorter_work_folder = output_dir / 'sorting_work_folder'
    sorting = sort_tetrodes(rec_sort, sorter_name, para, sorter_work_folder)

    final_output_folder = output_dir / 'final_sorting_result'
    if final_output_folder.exists():
        shutil.rmtree(final_output_folder)
    sorting.save(folder=final_output_folder)
    print(f"Sorting complete! Object saved to: {final_output_folder}")

    # 7-10. Analyzer, metrics, quality-check labels, Phy export, Phy auto-curation
    #       (recluster + cut + label), cleanup — see sorter_common.analyze_and_export.
    analyze_and_export(
        sorting, rec_saved, output_dir,
        n_jobs=n_jobs, file_stem=file_stem, cleanup=True,
    )


def finish_sort_from_processed_binary(output_dir, sorter_name, sorting_params, n_jobs):
    """Sort a recording whose raw data is gone, from its complete processed_binary/.

    This is the sort of an emptied sleep ip folder that was stopped before the
    Phy export. processed_binary/ is used as it is: without the raw data it
    cannot be made again, so today's filter settings are not compared with it.
    Nothing is deleted when it turns out not to be complete.
    """
    output_dir = Path(output_dir)
    file_stem = output_dir.name[:-len(f"_{sorter_name}_sorting_output")]
    if sorting_params is None:
        sorting_params = resolve_sorting_params(None)

    rec_saved, note = load_complete_processed_binary(output_dir / "processed_binary", recipe=None)
    if rec_saved is None:
        raise RuntimeError(
            f"The raw data of {file_stem} is not in the input folder, and its "
            f"processed_binary/ cannot be used ({note}). Copy the .rec from the "
            f"recording drive into the ip folder and run step 7 again.")

    print(f"\n--- Processing {file_stem} (raw data gone: from processed_binary/) ---")
    print(f"Output folder: {output_dir}")
    print(f"Sorting from the processed_binary/ of an earlier run "
          f"({rec_saved.get_num_samples()} samples, {rec_saved.get_num_channels()} channels), "
          f"with the filter settings of that run.")
    if has_phy_export(output_dir):
        # a re-sort (RESORT=1): the old curation is kept; processed_binary/ stays
        backup_dir = output_dir.with_name(
            f"{output_dir.name}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
        backup_dir.mkdir()
        (output_dir / "phy_export").rename(backup_dir / "phy_export")
        print(f"Previous phy_export kept in: {backup_dir}")
    keep_only_processed_binary(output_dir)
    sort_and_export(rec_saved, output_dir, file_stem, sorter_name, sorting_params, n_jobs)


def unfinished_sorts_without_raw(output_path, sorter_name, known_output_dirs):
    """Output folders with a complete processed_binary/ but no Phy export, whose
    raw data is not in the input folder (so no sort job was made for them)."""
    found = []
    for output_dir in sorted(Path(output_path).glob(f"*_{sorter_name}_sorting_output")):
        if output_dir in known_output_dirs or has_phy_export(output_dir):
            continue
        if (output_dir / "processed_binary" / PROCESSED_BINARY_NOTE).is_file():
            found.append(output_dir)
    return found


def run_sorting_pipeline(base_data_folder, output_data_folder, n_jobs=4, config=None,
                         resort=False, clear_sleep_ip=False):
    """
    Scans the base_data_folder for .rec files (read directly, no raw export
    needed) — plus, for recordings whose .rec is gone, old *.raw/*_group0.dat
    exports — and processes each one, outputting strictly to output_data_folder.

    `config` is the dict returned by load_sorting_config(); per-recording bad
    channels and reference channels are resolved from it by file stem.

    Recordings that already have a phy_export are not sorted again (e.g. after
    adding one new session to the folder); instead, at the end, the Phy
    auto-curation is run again on every export in output_data_folder that was
    not just made, from the sorter's units, replacing its curation (no backup;
    AUTO_CURATE_REDO=0 leaves them alone). `resort=True` sorts them again; their
    old phy_export is then moved to a dated backup folder first (see
    back_up_phy_export).

    `clear_sleep_ip=True`: a sleep input folder (pre/post) is emptied as soon as
    its processed_binary/ is complete and its LFP is in the NWB (sleep_ip.py).
    A sort that was stopped after that has no .rec any more; it is found by its
    processed_binary/ and finished from it.
    """
    config = config or {}
    sorter_name = resolve_sorter(config)
    sorting_params = resolve_sorting_params(config)
    print(f"Using sorter: {sorter_name}")
    base_path = Path(base_data_folder)
    output_path = Path(output_data_folder)

    # Ensure the main output directory exists
    output_path.mkdir(parents=True, exist_ok=True)

    rec_files = find_rec_files(base_path, recursive=True)
    have_rec = {_recording_name(f) for f in rec_files}
    dat_files = rec_files + [f for f in base_path.glob("**/*.raw/*_group0.dat")
                             if _recording_name(f) not in have_rec]

    if not dat_files:
        print(f"No .rec files (or *.raw/*_group0.dat exports) found under '{base_data_folder}'.")

    # Split parts of the same phase (..._post + ..._post2) are concatenated and
    # sorted as one recording; everything else is one sort per file, as before.
    groups = group_split_recordings(dat_files)
    n_concat = sum(1 for g in groups if len(g) > 1)
    print(f"Found {len(dat_files)} recording(s) -> {len(groups)} sort job(s)"
          + (f" ({n_concat} multi-part phase(s) will be concatenated)." if n_concat else "."))

    just_sorted = []   # their exports were curated by the post-sorting already

    # Sorts that were stopped after their raw data was deleted: finish them first.
    known_output_dirs = {sorting_output_dir(g[0], output_path, sorter_name) for g in groups}
    for output_dir in unfinished_sorts_without_raw(output_path, sorter_name, known_output_dirs):
        print(f"\n{'='*60}")
        print(f"Unfinished sort without raw data: {output_dir.name}")
        print(f"{'='*60}")
        just_sorted.append(output_dir / "phy_export")
        try:
            finish_sort_from_processed_binary(output_dir, sorter_name, sorting_params, n_jobs)
        except Exception as e:
            print(f"Error processing {output_dir.name}:\n{e}")
            traceback.print_exc()
            print("Skipping to next job...")

    for i, group in enumerate(groups, 1):
        first = group[0]
        name = _recording_name(first)
        label = (name if len(group) == 1
                 else f"{name}  (+{len(group) - 1} split part(s), concatenated)")
        print(f"\n{'='*60}")
        print(f"Job {i}/{len(groups)}: {label}")
        print(f"{'='*60}")

        # Already sorted? Then don't sort it again unless a re-sort was asked for.
        output_dir = sorting_output_dir(first, output_path, sorter_name)
        if has_phy_export(output_dir) and not resort:
            print(f"Already sorted: {output_dir.name}/phy_export exists — not sorted again. "
                  f"Its Phy export is auto-curated again at the end of step 7, which replaces "
                  f"its curation (AUTO_CURATE_REDO=0 keeps it).")
            print("To sort it again, set RESORT=1 in hm_tracker_paths.txt (or pass "
                  "--resort); the old phy_export is then backed up, not deleted.")
            continue

        bad_channel_ids, ref_channels, eeg_channel_ids = resolve_rat_settings(
            first.stem, config)
        just_sorted.append(output_dir / "phy_export")
        try:
            process_single_file(
                file_path=group,                      # single-item or multi-part list
                output_parent=output_path,
                n_jobs=n_jobs,
                bad_channel_ids=bad_channel_ids,
                ref_channels=ref_channels,
                eeg_channel_ids=eeg_channel_ids,
                sorter_name=sorter_name,
                sorting_params=sorting_params,
                clear_raw_folder=base_path if clear_sleep_ip else None,
            )
        except Exception as e:
            print(f"Error processing {first.name}:\n{e}")
            traceback.print_exc()
            print("Skipping to next job...")

    # The recordings that were sorted earlier: curate their Phy exports again.
    recurate_sorted_exports(output_path, skip=just_sorted)


# =========================================================
# HOW TO RUN
# =========================================================
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Tracker Headless Mode")

    # Input and Output arguments
    parser.add_argument('--input_folder', required=True,
                        help="Folder containing .rec files (or old .raw export folders)")
    parser.add_argument('--output_folder', required=True, help="Folder to store all outputs and Phy exports")
    parser.add_argument('--config', default=None,
                        help="Path to hm_tracker_paths.txt for per-rat bad/ref channel settings. "
                             "Defaults to ~/Desktop/hm_tracker_paths.txt if present.")
    parser.add_argument('--resort', action='store_true',
                        help="Sort recordings again even if they already have a phy_export "
                             "(the old phy_export is backed up first). Same as RESORT=1 in "
                             "the config file.")

    parser.add_argument('--clear_sleep_ip', action='store_true',
                        help="Empty the input folder as soon as processed_binary/ is complete, "
                             "when it is a sleep folder (pre/post) whose LFP is in the session "
                             "NWB. The runner passes this unless CLEAR_SLEEP_IP=0.")

    args = parser.parse_args()
    # The runner exports every config key into the environment, so RESORT=1 in
    # hm_tracker_paths.txt arrives here as an environment variable.
    resort = args.resort or _flag_is_on(os.environ.get("RESORT"))

    config_path = args.config
    if not config_path:
        default_config = Path(os.path.expanduser("~")) / "Desktop" / "hm_tracker_paths.txt"
        if default_config.exists():
            config_path = str(default_config)
    sorting_config = load_sorting_config(config_path)

    # Worker processes for the post-sorting analysis (waveforms, PCA, metrics):
    # as many as fit this computer. N_JOBS=<number> in hm_tracker_paths.txt forces
    # a number. (Writing processed_binary/ asks for itself: save_processed_binary.)
    n_jobs = machine.step_n_jobs()
    print(f"Post-sorting analysis: {n_jobs} worker process(es) (n_jobs).")

    try:
        run_sorting_pipeline(args.input_folder, args.output_folder, n_jobs=n_jobs,
                             config=sorting_config, resort=resort,
                             clear_sleep_ip=args.clear_sleep_ip)
    except Exception as e:
        print(f"\n[FATAL] Pipeline crashed for folder '{args.input_folder}':\n{e}")
        traceback.print_exc()
        print("[FATAL] Exiting with code 0 so the batch runner continues to the next folder.")