"""Build (or extend) one NWB file per HexMaze session from the tracker output.

What goes into the NWB file
    - the subject (rat number, age, species, sex)
    - the LFP, when an exported lfp_data.npy is found
    - a "Behavior" processing module with
        * "Position"      rat/head position in the maze (pixels); with TRACK_MODE = cameras
                          "Rat" is the neck and "MidBack" the middle of the back
        * "Head_Direction"  direction of the head (radians), only with TRACK_MODE = cameras
        * "DLC_Position"  DeepLabCut body parts, centered on mid_brain
        * "Metrics"       per-frame camera id and extracted frame index
        * "Trials_Data"   one row per transition from the trial-summary .txt
        * "Trials"        one row per planned trial (trial_table.py)

Command line options
    --rat_nr N          rat number used when RecordingMeta.xlsx has none (default 1)
    --sf                print the session folders that were found
    --sl                print every file that is loaded, with its shape
    --noprint           silence all output
    --sess_i N          first session folder to process, counted from 1 (default 1)
    --sess_f N          last session folder to process (default: the last one)
    --usecd             use the current directory as root folder
    --noroot            use an empty root, so --ip and --op are full paths
    --ip FOLDER         input folder that holds the session folders
    --op FOLDER         output folder (defaults to the input folder)
    --session_folder F  process only this one session folder

The pipeline (runner.py) calls it from src/nwb as
    python create_nwb.py --rat_nr N --noroot --ip <folder> --op <folder>

Expected layout of the input folder
    <input folder>/
        op1/        one folder per session, holding the .csv/.txt/.log/.npy files
        op2/
        20260629/   a folder named after the session date also works
"""
# --- standard library ---
import argparse  # command line options
import os  # devnull and atomic file replace
import sys  # sys.path and --noprint
from pathlib import Path  # folder and file paths
try:
    from colorama import Fore, Style, init
except ModuleNotFoundError:
    # colorama is purely cosmetic (colored terminal output). Fall back to
    # no-op shims so the NWB step runs fine without it installed.
    class _NoColor:
        def __getattr__(self, _):
            return ""
    Fore = Style = _NoColor()
    def init(*args, **kwargs):
        pass
from datetime import datetime  # session start times
from uuid import uuid4  # unique NWB identifiers

# --- third-party packages ---
import numpy as np  # arrays
import pandas as pd  # tables (.csv/.txt/.xlsx)
from dateutil import tz  # time zones
from hdmf.common import DynamicTable, VectorData
from pynwb import NWBFile, NWBHDF5IO, TimeSeries
from pynwb.base import ProcessingModule
from pynwb.behavior import BehavioralTimeSeries, CompassDirection, Position, SpatialSeries
from pynwb.file import Subject  # the rat

# --- our own helpers ---
# imported from self coded tools.
# The shared tool modules live in <repo>/src/tools. This script is launched with
# the cwd set to its own folder (src/nwb), so make the import work regardless of
# cwd: add src/ to sys.path so `import tools.*` resolves, and src/tools/ so the
# bare imports inside those modules (e.g. `from pathnames import ...`) resolve.
_SRC_DIR = Path(__file__).resolve().parent.parent          # <repo>/src
_TOOLS_DIR = _SRC_DIR / "tools"                            # <repo>/src/tools
for _p in (str(_SRC_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from tools import process_dataframe as pdf
from tools import session_geometry
import trial_table  # one row per trial, beside this script
from tools.pathnames import (
    find_paths,
    find_session_folders,
    parse_folder_name,
)
from tools.process_log import process_log  # reads the tracker .log
from tools.process_txt import process_txt  # reads the trial-summary .txt
init()  # let colorama translate the colour codes on Windows terminals

# ---------------------------------------------------------------------------
# Fixed metadata. These are the same for every session; the per-session values
# (start time, session id, description, rat number, age) are set in the main
# block below. Several functions read these names as module globals.
# ---------------------------------------------------------------------------

# All session times are written in Dutch local time (the lab's clock).
SESSION_TIMEZONE = tz.gettz("Europe/Amsterdam")

# We do not know the real birthday, so every rat gets the same placeholder.
RAT_BIRTHDAY = datetime(2019, 1, 1, 0, 0, 0, tzinfo=SESSION_TIMEZONE)

# file-level metadata
nwb_experimenter = "Person"
nwb_lab = "Genzel Lab"
nwb_institution = "Donders Institute, Radboud University"
nwb_experiment_description = "Rat HexMaze"
nwb_keywords = ["behavior", "ephys", "maze"]
nwb_related_publications = "N/A"

# subject metadata
species_name = "Rattus norvegicus"
sex = "M"

# the LFP TimeSeries in /acquisition
lfp_name = "lfp"
lfp_description = "lfp voltage"
lfp_unit = "uV"

# the processing module that holds all behaviour containers
behavior_name = "Behavior"
behavior_description = "Positional data"

# names of the containers inside the behaviour module
position_name = "Position"
dlc_position_name = "DLC_Position"
head_direction_name = "Head_Direction"
metrics_name = "Metrics"

# per-frame columns stored as "Metrics", with one description each
metrics_cols = ["region_id", "extracted_frame_idx"]
metrics_descriptions = ["id of camera in which rat is positioned", "Extracted Frame Index"]

# the trials table built from the trial-summary .txt
table_name = "Trials_Data"
table_description = "Trial transition and speed data from txt file"

# Set to True by --sl. Defined here too so the helpers work when this file is
# imported as a module (e.g. by the tests) instead of run as a script.
print_loading = False
# ---------------------------------------------------------------------------
# resolves a lookup key against a {normalized_key: Path} dict.
# First tries an exact (case-insensitive) match on the normalized key; if that
# misses, falls back to a suffix/substring match so e.g. a file whose normalized
# key ends with "coordinates_full_with_frames" is still found regardless of any
# extra prefix tokens (behaves like globbing "*Coordinates_Full_with_frames").
def resolve_path(key, paths):
    k = key.lower()
    if k in paths:
        return paths[k]
    # prefer an exact suffix match (key is the tail of the normalized key),
    # then fall back to a plain substring match; also check the real filename.
    for cand_key, path in paths.items():
        if cand_key.endswith(k) or k in cand_key or k in path.stem.lower():
            return path
    return None

# Which function loads which file type. Every loader returns a pandas
# DataFrame, except np.load which returns a numpy array.
FILE_READERS = {
    "log": process_log,
    "txt": process_txt,
    "csv": pd.read_csv,
    "npy": np.load,
}

# ---------------------------------------------------------------------------
def safe_read(key, paths, ext: str):
    """Load the file that `key` points to in `paths`, or return None.

    `paths` is one of the {normalized name: Path} dicts from find_paths
    (see tools/pathnames.py); `ext` picks the loader from FILE_READERS.
    A missing or unreadable file is not an error here: many sessions simply
    lack some files, so we return None and let the caller decide.
    """
    reader = FILE_READERS.get(ext.lower())
    if reader is None:
        raise Exception("Invalid .ext!")  # a wrong `ext` is a bug here: fail loudly
    try:  # a broken file must not stop the whole session
        file_path = resolve_path(key, paths)
        if file_path is None:
            if print_loading:
                print(f"{key}.{ext} not found.")
            return None  # many sessions simply lack some files

        loaded = reader(file_path)
        if print_loading:
            print(f"Loaded {key} from {file_path.name} [Shape: {loaded.shape}]")
        return loaded
    except Exception:
        if print_loading:
            print(f"{key}.{ext} not loaded.")
    return None
# ---------------------------------------------------------------------------

def read_first_file(paths, ext):
    """Load the first file of a {name: Path} dict, or None when it is empty."""
    if not paths:
        return None  # nothing of this type in the folder
    first_key = next(iter(paths))
    return safe_read(first_key, paths, ext)
# ---------------------------------------------------------------------------
def parse_ISO_8601(start, end=None, show_T: bool = False):
    """Age between two datetimes as an ISO 8601 duration string.

    Example: born 1 Jan 2025, measured 2 Jan 2026 -> "P1Y1D".
    See https://en.wikipedia.org/wiki/ISO_8601#Durations
    Hours/minutes/seconds are only written when show_T is True. A zero
    duration is written as "PT0D".
    """
    if end is None:
        end = datetime.now()

    # Whole years: one less when this year's birthday has not come yet.
    birthday_passed = (end.month, end.day) >= (start.month, start.day)
    years = end.year - start.year
    if not birthday_passed:
        years -= 1

    # Everything after the last birthday, split into days/hours/minutes/seconds.
    last_birthday = start.replace(year=start.year + years)
    leftover_seconds = int((end - last_birthday).total_seconds())
    days, leftover_seconds = divmod(leftover_seconds, 24 * 60 * 60)
    hours, leftover_seconds = divmod(leftover_seconds, 60 * 60)
    minutes, seconds = divmod(leftover_seconds, 60)

    duration = "P"
    if years:
        duration += f"{years}Y"
    if days:
        duration += f"{days}D"

    has_time_part = hours or minutes or seconds
    if show_T and has_time_part:
        duration += "T"
        if hours:
            duration += f"{hours}H"
        if minutes:
            duration += f"{minutes}M"
        if seconds:
            duration += f"{seconds}S"

    if not (years or days or has_time_part):
        duration += "T0D"
    return duration


# Row index of the frame whose 'Time (seconds)' is closest to 0.
# Returns None when no row has a time. (The old lookup of the row before the first
# non-negative time raised KeyError(-1) whenever the video started at or after
# time 0, and IndexError when every time was negative.)
def find_index_time_zero(df) -> "int | None":
    t = pd.to_numeric(df['Time (seconds)'], errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(t).any():
        return None
    return int(np.nanargmin(np.abs(t)))

# values above this are unix times, smaller ones session seconds (as in clock_qc.py
# and fix_txt_timestamps.py)
UNIX_MIN = 1e6

# `value` as a unix time (float), or None when it is missing or is not one
def unix_time_or_none(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) and value > UNIX_MIN else None
# ---------------------------------------------------------------------------
def create_nwb_file() -> NWBFile:
    """A new, empty NWBFile for the current session.
    Reads the session globals nwb_session_description, nwb_session_start_time
    and nwb_session_id (set in the main block) and the fixed nwb_* metadata.
    """
    # NWB wants a unique identifier per file; a random UUID guarantees that.
    unique_id = str(uuid4())
    new_file = NWBFile(
        identifier=unique_id,
        session_description=nwb_session_description,
        session_start_time=nwb_session_start_time,
        session_id=str(nwb_session_id),
        experimenter=[nwb_experimenter],
        lab=nwb_lab,
        institution=nwb_institution,
        experiment_description=nwb_experiment_description,
        keywords=nwb_keywords,
        related_publications=nwb_related_publications)
    return new_file


def create_subject() -> Subject:
    """The Subject (the rat) of the current session.

    Reads the globals subject_id, rat_age and rat_nr from the main block.
    """
    the_rat = Subject(subject_id=subject_id, age=rat_age, sex=sex,
                      species=species_name, description=f"Rat {rat_nr}")
    return the_rat
# ---------------------------------------------------------------------------
def add_subject() -> Subject:
    """Attach the subject to the global nwbfile, unless it already has one.

    An NWB file opened for appending can already carry a subject; pynwb does
    not allow replacing it, so we only report that and move on.
    """
    new_subject = create_subject()
    already_has_subject = nwbfile.subject is not None
    if already_has_subject:
        print(f"Failed to add subject! Rat {new_subject.subject_id} "
              f"might already exist in nwb file!")
        return new_subject
    nwbfile.subject = new_subject
    print(f"Added Rat {new_subject.subject_id}.")
    return new_subject

# The LFP as a TimeSeries, built from the globals lfp_data / lfp_timestamps
# and the fixed lfp_* names above. Returns None when the two do not match.
def create_timeseries() -> TimeSeries:
    data = np.asarray(lfp_data)
    ts = np.asarray(lfp_timestamps).reshape(-1)
    n = ts.shape[0]
    # pynwb needs time on axis 0. If a 2D array has time on axis 1, transpose.
    if data.ndim == 2 and data.shape[0] != n and data.shape[1] == n:
        data = data.T
    # A few samples' difference is an export quirk: truncate both to the common
    # length. More means the timestamps belong to something else (the 5 Hz EMG
    # timestamps once gave 627-sample LFP stubs): write no LFP rather than a wrong one.
    if data.shape[0] != n:
        m = min(data.shape[0], n)
        if abs(data.shape[0] - n) > max(10, 1e-4 * max(data.shape[0], n)):
            print(f"{Fore.RED}[LFP] data ({data.shape[0]}) and timestamps ({n}) do not belong "
                  f"together; the LFP is NOT written.{Style.RESET_ALL}")
            return None
        print(f"{Fore.YELLOW}[LFP] data ({data.shape[0]}) and timestamps ({n}) "
              f"length mismatch; truncating both to {m}.{Style.RESET_ALL}")
        data, ts = data[:m], ts[:m]
    lfp_series = TimeSeries(name=lfp_name, data=data, timestamps=ts,
                            unit=lfp_unit, description=lfp_description)
    return lfp_series


def add_timeseries(ts_name: str):
    """Put the LFP TimeSeries into nwbfile.acquisition, unless `ts_name` is there.

    Returns the TimeSeries (also when it was not added), or None when the LFP
    could not be built at all.
    """
    ts = create_timeseries()  # None when data and timestamps do not match
    if ts is None:
        return None

    if ts_name in nwbfile.acquisition:
        # (the wording of this message is historical; it is about the LFP)
        print("Failed to add subject! " + ts.name + " might already exist in nwb file!")
        return ts
    print("Added " + ts.name + ".")
    nwbfile.add_acquisition(ts)  # stored under /acquisition/<name>
    return ts  # the caller may want to inspect it


# The "Behavior" processing module (name and description from behavior_*),
# where position, metrics and trials are stored.
def create_behavior_module() -> ProcessingModule:
    """The session's behaviour module, reused when the NWB already has one.

    Step 8 creates the session NWB and step 4 appends into it, so on a re-run
    the module can already be there — creating it a second time would raise.
    """
    existing = nwbfile.processing.get(behavior_name)
    if existing is not None:
        print(f"Reusing the existing '{behavior_name}' processing module.")
        return existing
    new_module = nwbfile.create_processing_module(name=behavior_name,
                                                  description=behavior_description)
    return new_module
# ---------------------------------------------------------------------------
# adds a container to the behavior module unless that name is already present,
# so appending to an already-populated NWB never duplicates (or raises)
def behavior_add(module, obj):
    if obj is None:
        return False
    if obj.name in module.data_interfaces:
        print(f"'{obj.name}' is already in {module.name} — keeping the existing one.")
        return False
    module.add(obj)
    return True

# removes behaviour containers from an existing NWB so a re-track (step 4) writes
# fresh ones instead of behavior_add keeping the stale copies. Only the names
# given are dropped — LFP/EMG/motion (step 8), sleep scorings and units (step u)
# are untouched. HDF5 does not give the freed space back (src/nwb/compact_nwb.py does).
def drop_behavior_outputs(nwb_path, module_name, names):
    import h5py
    removed = []
    with h5py.File(str(nwb_path), "r+") as f:
        for n in names:
            p = f"processing/{module_name}/{n}"
            if p in f:
                del f[p]
                removed.append(n)
    return removed

def split_labels(df) -> list:
    """Names of the maze-frame points in `df`, e.g. "Rat_X" and "Rat_Y" -> "Rat".
    Only the uppercase _X/_Y columns count; DLC body parts use lowercase.
    """
    point_names = set()
    for column in df.columns:
        if column.endswith("_X") or column.endswith("_Y"):
            name_without_axis = column.rsplit("_", 1)[0]
            point_names.add(name_without_axis)
    return list(point_names)
# ---------------------------------------------------------------------------
# splits DLC bodypart labels (lowercase _x/_y suffix) from loaded dataframe
# e.g. "nose_x" -> nose ; ignores maze-frame columns like "Rat_X"
def split_dlc_labels(df):
    return list({
        col.rsplit('_', 1)[0]
        for col in df.columns
        if col.endswith(('_x', '_y'))
    })

def time_axis_arguments(df, rate):
    """How a series in `df` is placed in time, as keyword arguments for pynwb.
    With a 'Time (seconds)' column every sample gets its own timestamp;
    without it we can only say "samples come at a fixed rate".
    """
    if "Time (seconds)" in df.columns:
        return {"timestamps": df["Time (seconds)"].values}
    return {"rate": rate}
# ---------------------------------------------------------------------------

def create_position_obj(pos_name, df, rate=30.0, geometry=None) -> Position:
    """A Position container with one SpatialSeries per maze point in `df`.
    Each point (Rat, Head, ...) becomes an (n_frames, 2) array of x, y in pixels.
    """
    position = Position(name=pos_name)
    for point in split_labels(df):
        x_values = df[f"{point}_X"].values
        y_values = df[f"{point}_Y"].values
        xy = np.array([x_values, y_values]).T  # rows = frames, columns = x, y
        position.add_spatial_series(SpatialSeries(
            name=point,
            description=(f"(x,y) {point} position in HexMaze" if geometry is None else
                         f"(x,y) {'neck of the rat' if point == 'Rat' else point}, corrected maze picture, "
                         f"{geometry['px_per_m']:g} pixels per metre"),
            data=xy,
            unit="pixels",
            # the picture's own axes; the text of the stitched mode is kept as it always was
            reference_frame=("(0,0) is bottom left corner" if geometry is None else
                             "(0,0) is the top left corner of the maze map, x to the right, y DOWN"),
            **time_axis_arguments(df, rate),
        ))
    return position
# ---------------------------------------------------------------------------
def create_head_direction_obj(name, df, rate=30.0):
    """CompassDirection from the 'Head_Direction_deg' column (TRACK_MODE = cameras), else None."""
    if "Head_Direction_deg" not in df.columns:
        return None
    angle = np.radians(pd.to_numeric(df["Head_Direction_deg"], errors="coerce").to_numpy(float))
    return CompassDirection(name=name, spatial_series=SpatialSeries(
        name="head_direction",
        description="direction of the head from ears, snout and midbrain; NaN where it is uncertain",
        data=angle,
        unit="radians",
        reference_frame="0 = to the right on the maze map, pi/2 = up, counter-clockwise "
                        "(Position has y pointing down: movement direction = atan2(-dy, dx))",
        **time_axis_arguments(df, rate),
    ))
# ---------------------------------------------------------------------------
KEYPOINTS_NAMES = ("DLC_Keypoints", "DLC_Keypoints_Certainty", "Head_Direction_Error")

def create_keypoint_objs(op_dir):
    """TRACK_MODE = cameras: every body point at its real place in the maze (cm), its certainty and the
    expected error of the head direction, from *_Tracking_cm.csv. Empty list without that file."""
    files = sorted(Path(op_dir).glob("*_Tracking_cm.csv"))
    if not files:
        return []
    t = pd.read_csv(files[0])
    points = [c[:-2] for c in t.columns if c.endswith("_p")]
    place = lambda q: "neck_seen" if q == "neck" else q       # "neck" itself is the final position
    seconds = t["Seconds"].to_numpy(float)
    position = Position(name=KEYPOINTS_NAMES[0])
    for q in points:
        position.add_spatial_series(SpatialSeries(
            name=q, description=f"(x,y) {q} on the maze map, as seen; NaN = not seen",
            data=t[[f"{place(q)}_x_cm", f"{place(q)}_y_cm"]].to_numpy(np.float32), unit="cm", timestamps=seconds,
            reference_frame="origin of the maze calibration, x to the right, y DOWN"))
    return [position,
            TimeSeries(name=KEYPOINTS_NAMES[1], description="certainty (0 to 1) of the body points, columns: " + ", ".join(points),
                       data=t[[q + "_p" for q in points]].to_numpy(np.float32), unit="1", timestamps=seconds),
            TimeSeries(name=KEYPOINTS_NAMES[2], description="expected error of Head_Direction",
                       data=t["head_error_deg"].to_numpy(np.float32), unit="degrees", timestamps=seconds)]
# ---------------------------------------------------------------------------
# creates position object to hold DLC bodypart data in the form of SpatialSeries
# reads lowercase _x/_y columns; coordinates are head-centered on mid_brain
def create_dlc_position_obj(pos_name, df, rate=float(30), unit="pixels"):
    labels = split_dlc_labels(df)
    # A Position must hold at least one SpatialSeries. If this session has no
    # DLC bodypart (_x/_y) columns, return None so the caller can skip adding
    # an invalid empty Position (which pynwb warns about and writes anyway).
    if not labels:
        return None
    position_obj = Position(name=pos_name)
    for label in labels:
        if 'Time (seconds)' in df.columns:
            spatial_series_obj = SpatialSeries(
                name=label,
                description=f"(x,y) {label} DLC position, centered on mid_brain",
                data=np.array([df[f'{label}_x'].values, df[f'{label}_y'].values]).T,
                timestamps=df['Time (seconds)'].values,
                unit=unit,
                reference_frame="(0,0) is mid_brain (head-centered)",
            )
        else:
            spatial_series_obj = SpatialSeries(
                name=label,
                description=f"(x,y) {label} DLC position, centered on mid_brain",
                data=np.array([df[f'{label}_x'].values, df[f'{label}_y'].values]).T,
                rate=rate,
                unit=unit,
                reference_frame="(0,0) is mid_brain (head-centered)",
            )
        position_obj.add_spatial_series(spatial_series_obj)
    return position_obj

def create_metric_timeseries(df, df_filtered, descriptions, rate=1.0) -> list:
    """One TimeSeries per column of `df_filtered`.
    `df` only supplies the time axis ('Time (seconds)'); `descriptions` is
    matched to the columns by position, and a column without one gets
    "No description".
    """
    time_axis = time_axis_arguments(df, rate)
    series_list = []
    for position_in_list, column in enumerate(df_filtered.columns):
        text = "No description"
        if position_in_list < len(descriptions):
            text = descriptions[position_in_list]
        series_list.append(TimeSeries(
            name=column,
            description=text,
            data=df_filtered[column].to_numpy(),
            unit="N/A",
            **time_axis,
        ))
    return series_list
# ---------------------------------------------------------------------------
def create_metrics_object(timeseries_list, metrics_name) -> BehavioralTimeSeries:
    """Group the metric TimeSeries in one BehavioralTimeSeries container."""
    container = BehavioralTimeSeries(name=metrics_name)
    for series in timeseries_list:
        container.add_timeseries(series)
    return container
# ---------------------------------------------------------------------------
# reads the per-session scalar metadata (row 0) from RecordingMeta.xlsx in the
# session folder. Returns a dict with whatever of Rat_ID/Date/Repeat/Day/Session/
# Goal_Node is present (coerced to int where possible), or {} if no file/rows.
# This is the authoritative source for rat id, session date and repeat/day/session.
def read_recording_meta(session_dir):
    meta_paths = list(Path(session_dir).glob("RecordingMeta.xlsx"))
    if not meta_paths:
        return {}
    try:
        df = pd.read_excel(meta_paths[0], sheet_name=0)
    except Exception as e:
        print(f"Could not read RecordingMeta.xlsx ({e}).")
        return {}
    if len(df) == 0:
        return {}
    row = df.iloc[0]
    out = {}
    for key in ("Rat_ID", "Date", "Repeat", "Day", "Session", "Goal_Node"):
        if key in df.columns and pd.notna(row[key]):
            try:
                out[key] = int(row[key])
            except (TypeError, ValueError):
                out[key] = row[key]
    return out

def read_goal_node(session_dir) -> "int | None":
    """The session's goal node from RecordingMeta.xlsx (an int), or None."""
    meta = read_recording_meta(session_dir)
    return meta.get("Goal_Node")
# ---------------------------------------------------------------------------
# Trial windows on the position clock (used for the trials table below).
def trial_windows_on_position_clock(df_coords):
    """{trial_num: (start_s, end_s)} on the POSITION clock, from the coordinate file.

    The trial times parsed out of the tracker .txt are "Sync Seconds": a
    behavioural-sync clock that is offset from, and drifts against, the video clock
    the positions and spikes live on. Worse, the .txt writes that field as a unix
    float in some sessions and as HH:MM:SS in others, so process_txt returns two
    incompatible scales (see parse_time). Neither can be compared with
    Position.timestamps.

    The coordinate file already carries Trial_Num per frame alongside the frame's
    position timestamp, so the trial boundaries can be read straight off the same
    clock the positions use. That is what plot_trials and visualize_nwb do, and it
    is the only derivation that lines up for every session.

    Returns {} if the coordinate file lacks the columns.
    """
    if df_coords is None:
        return {}
    cols = set(df_coords.columns)
    tcol = next((c for c in ("Time (seconds)", "Timestamp") if c in cols), None)
    if "Trial_Num" not in cols or tcol is None:
        return {}
    tnum = pd.to_numeric(df_coords["Trial_Num"], errors="coerce")
    secs = pd.to_numeric(df_coords[tcol], errors="coerce")
    ok = tnum.notna() & secs.notna()
    out = {}
    for k, grp in secs[ok].groupby(tnum[ok]):
        if len(grp):
            out[int(k)] = (float(grp.min()), float(grp.max()))
    return out


def create_trials_table(df, table_name, description, goal_node=None, session_scalars=None,
                        position_clock_windows=None):
    """Build the NWB table that holds the trial transitions, one row per row of `df`.

    Arguments:
        df: trial DataFrame from process_txt; every column becomes a table column
        table_name: name of the table inside the NWB file
        description: free-text description stored with the table
        goal_node: session Goal_Node scalar, added as a repeated column
        session_scalars: dict of session-level scalars (e.g. Repeat/Day/Session
            from RecordingMeta.xlsx), each added as a repeated per-trial column

    Gives back the DynamicTable (not yet added to any NWB file)."""
    # every .txt column is copied as it is, under its own name
    columns = [
        VectorData(name=column, description=f"Column: {column}", data=df[column].values)
        for column in df.columns
    ]

    # The goal node is one value for the whole session. Repeat it on every row so
    # each trial row carries it, and store it as bytes like the scalars below.
    has_goal_node = goal_node is not None
    if has_goal_node:
        goal_as_bytes = str(goal_node).encode()
        goal_per_row = np.array([goal_as_bytes] * len(df), dtype=object)
        columns.append(VectorData(name="Goal_node", description="Column: Goal_node",
                                  data=goal_per_row))

    # add per-trial session scalars (Repeat / Day / Session) the same way: one
    # constant session value repeated across every trial row, stored as bytes.
    for name, val in (session_scalars or {}).items():
        if val is None:
            continue
        columns.append(VectorData(
            name=name,
            description=f"Session-level {name} from RecordingMeta.xlsx",
            data=np.array([str(val).encode()] * len(df), dtype=object),
        ))

    # Trial start/end on the POSITION clock. Trial_start_time / Trial_end_time above
    # come from the .txt "Sync Seconds" field and are NOT comparable with
    # Position.timestamps — they arrive as unix floats in some sessions and as
    # seconds-since-midnight in others. These two columns are the ones any spatial
    # analysis should use.
    if position_clock_windows and "Trial_Num" in df.columns:
        tn = pd.to_numeric(df["Trial_Num"], errors="coerce")
        starts = np.array([position_clock_windows.get(int(v), (np.nan, np.nan))[0]
                           if pd.notna(v) else np.nan for v in tn], dtype=float)
        ends = np.array([position_clock_windows.get(int(v), (np.nan, np.nan))[1]
                         if pd.notna(v) else np.nan for v in tn], dtype=float)
        n_ok = int(np.isfinite(starts).sum())
        print(f"  trials table: {n_ok}/{len(df)} rows given position-clock times "
              f"({len(position_clock_windows)} trials matched from the coordinate file)")
        columns.append(VectorData(
            name="Trial_start_s",
            description="Trial start, seconds on the Position/spike clock "
                        "(from the coordinate file's Trial_Num blocks). Use this, "
                        "not Trial_start_time, for anything spatial.",
            data=starts))
        columns.append(VectorData(
            name="Trial_end_s",
            description="Trial end, seconds on the Position/spike clock "
                        "(from the coordinate file's Trial_Num blocks). Use this, "
                        "not Trial_end_time, for anything spatial.",
            data=ends))
    else:
        print("  WARNING: no position-clock trial times available; Trials_Data will "
              "carry only the .txt sync-clock times, which do not align with "
              "Position.timestamps.")

    return DynamicTable(name=table_name, description=description, columns=columns)
# ---------------------------------------------------------------------------
# --- the two helpers below are kept for scripts that use them; main does not ---
def extract_trials(df) -> tuple:
    """First and last frame of every trial in a per-frame coordinate table.
    Frames outside a trial have Trial_Num = NaN, so a trial starts where a
    numbered frame follows a NaN (or the file start) and ends where it is
    followed by a NaN (or the file end).
    Returns two DataFrames with the columns Frame_Index and Trial_Num.
    """
    in_trial = df["Trial_Num"].notna()
    frame_before_is_outside = df["Trial_Num"].shift(1).isna()
    frame_after_is_outside = df["Trial_Num"].shift(-1).isna()
    first_frames = df.loc[in_trial & frame_before_is_outside, ["Frame_Index", "Trial_Num"]]
    last_frames = df.loc[in_trial & frame_after_is_outside, ["Frame_Index", "Trial_Num"]]
    return first_frames, last_frames
# ---------------------------------------------------------------------------
def add_trials(nwbfile, df) -> None:
    """Fill the NWB's own trials table from a per-frame table (not used by main).
    Adds start_frame/stop_frame columns and one trial per Trial_Num block, timed
    with the 'Time (seconds)' column.
    """
    nwbfile.add_trial_column(name="start_frame", description="frame index of trial start")
    nwbfile.add_trial_column(name="stop_frame", description="frame index of trial stop")
    first_frames, last_frames = extract_trials(df)
    seconds = df["Time (seconds)"].values
    for start_frame, stop_frame in zip(first_frames["Frame_Index"], last_frames["Frame_Index"]):
        nwbfile.add_trial(start_time=seconds[start_frame], stop_time=seconds[stop_frame],
                          start_frame=start_frame, stop_frame=stop_frame)


# ---------------------------------------------------------------------------
# Helpers for the main block
# ---------------------------------------------------------------------------

def build_argument_parser():
    """The command line options (see the top of this file)."""
    parser = argparse.ArgumentParser(description="Takes arguments")
    parser.add_argument("--rat_nr", type=int, default=1, required=False,
                        help="Rat number, used when RecordingMeta.xlsx has no Rat_ID (e.g. --rat_nr 1)")
    parser.add_argument("--sf", action="store_true", help="Show input folders")
    parser.add_argument("--noprint", action="store_true", help="Disable all console output/printing")
    parser.add_argument("--sl", action="store_true", help="Show loading of files, including shapes")
    parser.add_argument("--usecd", action="store_true", help="Use current directory as root")
    parser.add_argument("--noroot", action="store_true",
                        help="Set root to empty string, allowing ip and op to be completely independent")
    parser.add_argument("--ip", type=str, required=False, help="Input folder holding the session folders")
    parser.add_argument("--op", type=str, required=False, help="Output folder (default: the input folder)")
    parser.add_argument("--sess_i", type=int, default=1, required=False,
                        help="First session folder to process, counted from 1")
    parser.add_argument("--sess_f", type=int, required=False,
                        help="Last session folder to process (default: the last one)")
    parser.add_argument("--session_folder", type=str, required=False,
                        help="Optional: process only this session folder")
    return parser


def resolve_root_and_folders(args):
    """(root, input_folder, output_folder) as strings; the full path is root + folder.

    Each folder ends with "/" so a session folder name can simply be appended.
    """
    root = r"S:\Data\Rat1"  # the lab default
    if args.usecd:
        root = os.getcwd() + "/"  # the folder the script is started from
    if args.noroot:
        root = ""  # --ip / --op are complete paths on their own (wins over --usecd)

    input_folder = r"nwb_data/" if args.ip is None else args.ip + "/"
    # without --op the NWB files are written next to the input
    output_folder = input_folder if args.op is None else args.op + "/"
    return root, input_folder, output_folder

def collect_session_paths(session_folders, notes, show_folders):
    """find_paths() for every session folder, in the same order.

    A folder name can carry a note in brackets; find_session_folders split it
    off, so it is glued back on here to get the real folder on disk.
    """
    if show_folders:
        print("Found session folders: \n")
    all_paths = []
    for folder, note in zip(session_folders, notes):
        real_folder = folder
        if note != "":
            real_folder = folder.with_name(folder.name + note)
        folder_paths = find_paths(real_folder)
        all_paths.append(folder_paths)
        if show_folders:
            print(f"    Session {real_folder.name}:")
            print(folder_paths, '\n')
    return all_paths


def date_from_folder_name(folder_name, timezone):
    """The session date when the folder is named YYYYMMDD, else None."""
    if not (len(folder_name) == 8 and folder_name.isdigit()):
        return None
    try:
        parsed = datetime.strptime(folder_name, "%Y%m%d")
    except ValueError:
        return None  # e.g. "20261399" has the right shape but is no date
    return parsed.replace(tzinfo=timezone)

if __name__ == '__main__':  # run as a script, not imported
    args = build_argument_parser().parse_args()

    if args.noprint:  # send everything this script prints to the null device
        silent = open(os.devnull, "w")
        sys.stdout = silent
        sys.stderr = open(os.devnull, "w")

    print_loading = args.sl  # --sl: safe_read reports every file it loads

    root, input_folder, output_folder = resolve_root_and_folders(args)
    for label, folder in (("Input", input_folder), ("Output", output_folder)):
        print(f"{label} folder: {root + folder}")

    # One folder per session. A folder like "session_1 (rat was sick)" comes
    # back as the folder "session_1" plus the note " (rat was sick)".
    session_folders, notes = find_session_folders(Path(root + input_folder))

    only_one_folder = args.session_folder is not None
    if only_one_folder:
        # --session_folder: just this folder (its note split off like above)
        folder_name, folder_note = parse_folder_name(Path(args.session_folder).name)
        session_folders = [Path(root + input_folder + folder_name)]
        notes = [folder_note]
    else:
        # Package op* output folders (op6, op12, ...) AND session-date-named
        # folders (YYYYMMDD) — both hold the per-session NWB data (coordinates,
        # trials, LFP). A date folder is only kept if its name also appears in a
        # file/subfolder inside it (so it really is that session's folder). This
        # skips ip*, yolov_models, etc. An explicit --session_folder bypasses this.
        def _keep_session_folder(f):
            n = f.name
            if n.lower().startswith("op") and len(n) > 2 and n[2].isdigit():
                return True
            if len(n) == 8 and n.isdigit():
                try:
                    return any(n in c.name for c in f.iterdir())
                except OSError:
                    return False
            return False
        kept = [(f, nt) for f, nt in zip(session_folders, notes) if _keep_session_folder(f)]
        session_folders = [f for f, _ in kept]
        notes = [nt for _, nt in kept]
        print(f"Filtered to {len(session_folders)} op*/session folder(s): "
              f"{[f.name for f in session_folders]}")
    session_paths = collect_session_paths(session_folders, notes, show_folders=args.sf)
    # --sess_i / --sess_f count from 1 and include both ends
    first_session_index = args.sess_i - 1
    last_session_number = args.sess_f if args.sess_f is not None else len(session_folders)

    for session_i in range(first_session_index, last_session_number):
        paths = session_paths[session_i]  # the files found in this session folder
        # Load every input. A file that is missing comes back as None.
        df_coordinates = safe_read("Coordinates_Full", paths.csv_paths, "csv")  # only loaded for --sl
        df_coordinates_with_frames = safe_read("Coordinates_Full_with_frames", paths.csv_paths, "csv")
        df_framewise_ts = safe_read("framewise_ts", paths.csv_paths, "csv")
        df_framewise_seconds = safe_read('framewise_seconds', paths.csv_paths, 'csv')
        df_log = read_first_file(paths.log_paths, "log")
        df_txt = read_first_file(paths.txt_paths, "txt")
        lfp_channels = safe_read("lfp_channels", paths.numpy_paths, "npy")
        lfp_data = safe_read("lfp_data", paths.numpy_paths, "npy")
        # the LFP's OWN timestamps: the key 'lfp_timestamps' also suffix-matches the
        # 5 Hz *_emg_from_lfp_timestamps.npy, which sorts first
        lfp_data_path = resolve_path('lfp_data', paths.numpy_paths)
        lfp_ts_path = (lfp_data_path.with_name(lfp_data_path.name.replace("lfp_data", "lfp_timestamps"))
                       if lfp_data_path is not None else None)
        lfp_timestamps = np.load(lfp_ts_path) if lfp_ts_path is not None and lfp_ts_path.exists() \
            else safe_read('lfp_timestamps', paths.numpy_paths, 'npy')

        # The positions, with a 'Time (seconds)' column added when the framewise
        # seconds file exists.
        df = df_coordinates_with_frames
        if df_framewise_seconds is not None and df_coordinates_with_frames is not None:
            # Matched on Frame_Index, not row order: a coordinate file that skips or
            # repeats a frame would otherwise shift every later position in time.
            df = pdf.merge_on_frame(df_coordinates_with_frames, df_framewise_seconds,
                                    'Time (seconds)')
        # Skip sessions without positional data — Coordinates_Full_with_frames.csv
        # is required to build the NWB behavior module. Without it df is None and
        # everything downstream (df.columns, position objects) would crash.
        if df is None:
            print(f"{Fore.RED}[SKIP] Session '{session_folders[session_i].name}': "
                  f"no Coordinates_Full_with_frames.csv found; skipping.{Style.RESET_ALL}")
            continue

        # ----- per-session metadata -----
        timezone = SESSION_TIMEZONE
        # Per-session scalar metadata from RecordingMeta.xlsx — authoritative
        # source for rat id / date / repeat / day / session / goal node.
        rec_meta = read_recording_meta(session_folders[session_i])

        # unix time of the frame closest to session time 0 (None: not available)
        ts = None
        index_time_zero = find_index_time_zero(df) if 'Time (seconds)' in df.columns else None
        if index_time_zero is not None:
            if 'Timestamp' in df_coordinates_with_frames.columns:
                ts = unix_time_or_none(df_coordinates_with_frames['Timestamp'].iloc[index_time_zero])
            # The tracker reads the framewise SECONDS file when there is one, and then
            # 'Timestamp' holds session seconds (~0 here), not unix time — which used
            # to give a new NWB a session start in 1970. That frame's unix time is in
            # the framewise_ts file.
            frame_col = pdf._frame_column(df)
            ts_frame_col = pdf._frame_column(df_framewise_ts) if df_framewise_ts is not None else None
            if ts is None and frame_col is not None and ts_frame_col is not None:
                frame = pd.to_numeric(df[frame_col], errors='coerce').iloc[index_time_zero]
                same_frame = pd.to_numeric(df_framewise_ts[ts_frame_col], errors='coerce') == frame
                if same_frame.any():
                    ts = unix_time_or_none(df_framewise_ts.loc[same_frame].iloc[0, 1])

        if ts is not None:
            # ts is a unix timestamp (seconds since 1970-01-01 UTC). Convert the
            # instant to a tz-aware Amsterdam datetime with fromtimestamp so that
            # session_start_time.timestamp() round-trips back to ts. (The old code
            # built a naive-UTC wallclock and .replace(tzinfo=...)-stamped Amsterdam
            # onto it WITHOUT converting, leaving session_start_time off by the tz
            # offset — its .timestamp() was ~2 h behind the true recording time.)
            nwb_session_start_time = datetime.fromtimestamp(float(ts), tz=timezone)

        if ts is None:
            # No unix time for the video: only the session DAY can be known. Try
            # the folder name first (when it is a YYYYMMDD date).
            session_date = date_from_folder_name(str(session_folders[session_i].name), timezone)
            # Next, fall back to the Date (YYYYMMDD) in RecordingMeta.xlsx.
            if session_date is None and rec_meta.get("Date"):
                try:
                    session_date = datetime.strptime(str(int(rec_meta["Date"])), "%Y%m%d")
                    session_date = session_date.replace(tzinfo=timezone)
                except Exception:
                    pass

            if session_date is None:  # last resort: today
                session_date = datetime.now()  # the NWB still needs some start time

            # A day without a clock time: start it at 09:00 local time.
            nwb_session_start_time = session_date.replace(
                hour=9, minute=0, second=0, tzinfo=timezone)

        # nwb metadata — derive rat / date / session identifiers from the real
        # session metadata (RecordingMeta.xlsx) instead of the op-folder name and
        # a hard-coded 'Rat1'. session_id is the session date; the description
        # spells out rat, date and repeat/day/session so the session is unambiguous.
        rat_id = rec_meta.get("Rat_ID", args.rat_nr)
        date_str = (str(int(rec_meta["Date"])) if rec_meta.get("Date")
                    else nwb_session_start_time.strftime("%Y%m%d"))
        nwb_session_id = date_str
        _desc = [f"Rat{rat_id} HexMaze session {date_str}"]
        for _lbl in ("Repeat", "Day", "Session"):
            if rec_meta.get(_lbl) is not None:
                _desc.append(f"{_lbl} {rec_meta[_lbl]}")
        if rec_meta.get("Goal_Node") is not None:
            _desc.append(f"Goal_Node {rec_meta['Goal_Node']}")
        nwb_session_description = ", ".join(_desc)
        # rat/subject metadata (rat number from RecordingMeta.xlsx, else --rat_nr)
        rat_nr = str(rec_meta.get("Rat_ID", args.rat_nr))
        subject_id = rat_nr.zfill(3)                     # e.g. "6" -> "006"
        rat_age = parse_ISO_8601(RAT_BIRTHDAY, nwb_session_start_time)
        # goal node + repeat/day/session scalars (from RecordingMeta.xlsx) to
        # attach to the trials table as repeated per-trial columns.
        goal_node = rec_meta.get("Goal_Node")
        session_scalars = {k: rec_meta.get(k) for k in ("Repeat", "Day", "Session")}
        # The nwbfile lives IN the op folder itself, named <rat>_<session>.nwb
        # (e.g. Rat6_20260629.nwb). Both the folder and the rat/session tokens
        # are taken from the session's own coordinate file, whose name is
        # "<date>_<Rat#>_Coordinates_Full...": its parent IS the op folder, and
        # its stem prefix gives the date + rat. Fall back to the discovered
        # session folder / its name if the coordinate file can't be located.
        coord_path = (resolve_path('Coordinates_Full_with_frames', paths.csv_paths)
                      or resolve_path('Coordinates_Full', paths.csv_paths))
        if coord_path is not None:
            op_dir = coord_path.parent
            stem_parts = coord_path.stem.split("_")
        else:
            op_dir = Path(root + output_folder) / session_folders[session_i].name
            stem_parts = session_folders[session_i].name.split("_")

        # Step 8 already wrote this session's NWB (its name carries the
        # recording's phase postfix, e.g. Rat5_20260807_post.nwb). Find that
        # file rather than recomputing the name — the op folder is called op1 /
        # op6 and has no postfix to derive it from, so recomputing here would
        # invent a second file. Only when there is none do we name a fresh one.
        import sleep_nwb_writer as _snwb
        existing = _snwb.find_session_nwb(op_dir)
        if existing is not None:
            output_name = existing.name
        elif (len(stem_parts) >= 2 and stem_parts[0].isdigit()
                and stem_parts[1].lower().startswith("rat")):
            output_name = f"{stem_parts[1]}_{stem_parts[0]}.nwb"   # Rat6_20260629.nwb
        else:
            output_name = f"{session_folders[session_i].name}.nwb"

        output_path = str(op_dir / output_name)

        # trial windows read off the same clock the positions use — the .txt
        # "Sync Seconds" cannot be compared with Position.timestamps
        pos_windows = (trial_windows_on_position_clock(df)
                       or trial_windows_on_position_clock(df_coordinates_with_frames))
        try:
            all_trials = trial_table.trial_rows(op_dir, df, pos_windows)    # one row per trial, None: no RecordingMeta
        except Exception as e:                                             # never lose the behaviour over it
            print(f"No '{trial_table.NAME}' table: {type(e).__name__}: {e}")
            all_trials = None

        # open the session nwb file
        # Step 8 (export_sleep_nwb.py) creates this file with the LFP / EMG /
        # motion the sleep scorer reads, and a scorer's result may already be
        # stored in it, so an existing file is APPENDED to in place and never
        # rewritten — a rewrite would throw that work away.
        nwb_io = None
        if Path(output_path).is_file():
            # Replace (not keep) the behaviour this run is about to write, so a
            # re-tracked session's NWB gets the new position/trials. A container
            # whose source is missing this run (no DLC columns, no .txt) is kept.
            replace = [position_name, "Metrics"]
            if "Head_Direction_deg" in df.columns:
                replace.append(head_direction_name)
            if split_dlc_labels(df):
                replace.append(dlc_position_name)
            if any(Path(op_dir).glob("*_Tracking_cm.csv")):
                replace += KEYPOINTS_NAMES
            if df_txt is not None:
                replace.append(table_name)
            if all_trials is not None:
                replace.append(trial_table.NAME)
            dropped = drop_behavior_outputs(output_path, behavior_name, replace)
            if dropped:
                print(f"Replacing existing behaviour in the NWB: {', '.join(dropped)}")
            nwb_io = NWBHDF5IO(output_path, mode="r+")
            nwbfile = nwb_io.read()
            print(f"Appending to the existing nwb file {output_path}.")
        if nwb_io is None:
            nwbfile = create_nwb_file()  # in memory only until it is saved below
            print("Created nwb file for session " + str(nwb_session_id) + ".")
        # ----- fill the NWB file -----
        subject = add_subject()  # skipped when the file already has one
        # a note from the folder name, e.g. "op1 (camera 3 flickered)"
        has_note = notes[session_i] != ""
        session_note = notes[session_i].strip()
        if has_note:
            nwbfile.notes = session_note
            print(f"Added note: {session_note}")
        # the LFP goes into /acquisition, when this session has one
        lfp = add_timeseries(lfp_name) if lfp_data is not None else None
        # everything behavioural lives in one processing module
        behavior_module = create_behavior_module()  # reused when it exists
        geometry = session_geometry.read(op_dir)       # None: tracked in the stitched picture
        behavior_add(behavior_module, create_position_obj(position_name, df, geometry=geometry))
        head_direction = create_head_direction_obj(head_direction_name, df)
        if head_direction is not None:
            behavior_add(behavior_module, head_direction)
        for keypoint_obj in create_keypoint_objs(op_dir) if geometry is not None else []:
            behavior_add(behavior_module, keypoint_obj)
        # create dlc position object (head-centered bodypart coordinates)
        dlc_position_obj = create_dlc_position_obj(dlc_position_name, df, unit="pixels" if geometry is None else "cm")

        # add dlc position object to behavior module (skip when this session
        # has no DLC bodypart data, i.e. create_dlc_position_obj returned None)
        if dlc_position_obj is not None:
            behavior_add(behavior_module, dlc_position_obj)
        else:
            print("No DLC bodypart (_x/_y) columns found — skipping DLC_Position.")

        # per-frame metrics: only the metric columns this session really has
        present_metric_cols = [c for c in metrics_cols if c in df.columns]
        df_filtered = df[present_metric_cols]
        # descriptions of the columns that are present, in the same order (a
        # missing first column must not hand its description to the second)
        metric_timeseries_list = create_metric_timeseries(
            df, df_filtered,
            [d for c, d in zip(metrics_cols, metrics_descriptions) if c in df.columns])
        metrics_obj = create_metrics_object(metric_timeseries_list, metrics_name)
        behavior_add(behavior_module, metrics_obj)
        # the trials table needs the trial-summary .txt
        has_trial_txt = df_txt is not None
        if has_trial_txt:
            trials_table = create_trials_table(df_txt, table_name, table_description,
                goal_node,
                session_scalars=session_scalars,
                position_clock_windows=pos_windows)
            behavior_add(behavior_module, trials_table)
        if all_trials is not None:
            behavior_add(behavior_module, trial_table.to_nwb(all_trials))
            print(f"  one row per trial: {len(all_trials)} trials")
        # save the nwbfile (its path was resolved before the file was opened)
        if nwb_io is not None:
            # Appending in place: the file already holds step 8's LFP/EMG/motion
            # and possibly a scorer's result, so it is added to, never rewritten.
            try:
                nwb_io.write(nwbfile)
                print(f"Appended to {output_path}!")
            except Exception as e:
                print(f"{Fore.RED} ---[ERROR]--- Appending to NWB file {output_path} "
                      f"failed: {type(e).__name__}: {e}{Style.RESET_ALL}")
            finally:
                nwb_io.close()
        else:
            # Fresh file: write to a temp file *next to* the target first, then
            # atomically replace. This way a failed/interrupted write (common on
            # network mounts) never truncates or corrupts a previously-good .nwb
            # file, since NWBHDF5IO("w") zeroes the target the instant it opens.
            # Keep the '.nwb' suffix on the temp file too (insert '.tmp' before
            # it) so pynwb/HDF5 don't warn about a non-.nwb extension.
            tmp_path = str(op_dir / (Path(output_name).stem + ".tmp.nwb"))
            try:
                with NWBHDF5IO(tmp_path, "w") as io:
                    io.write(nwbfile)
                os.replace(tmp_path, output_path)
                print(f"Saved to {output_path}!")
            except Exception as e:
                # Clean up the partial temp file so it doesn't linger.
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
                print(f"{Fore.RED} ---[ERROR]--- Saving NWB file to {output_path} failed: "
                      f"{type(e).__name__}: {e}{Style.RESET_ALL}")
