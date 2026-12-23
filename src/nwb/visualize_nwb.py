"""
Runner step [v]: visualize the curated Units in a session NWB.

Runs AFTER step [u] (the NWB must already carry the curated Units table, and
ideally waveform_mean). For each op folder it reads:
  - the session NWB               <op>/Rat*_*.nwb      (units, position, metrics)
  - the phy export                <op>/*_sorting_output/phy_export
                                    (amplitudes.npy for the amplitude-vs-time plot)
  - RecordingMeta.xlsx            <op>/RecordingMeta.xlsx   (per-trial Trial_Type + times)

and writes PDFs into <op>/visualization/:

  summary.pdf
    - scatter of peak-to-trough duration vs firing rate (good units, coloured by
      putative cell type) with the classification thresholds drawn
    - distribution (histogram) of every quality metric
    - place fields of ALL putative pyramidal cells overlaid, one colour per cell

  Unit_<clusterid>.pdf   (one per GOOD unit)
    page 1  - spike amplitude vs time, mean waveform template, and a text panel
              labelling the unit pyramidal / interneuron with its key stats
    page 2+ - rate map (full duration); rate map of each of the 24 trials; rate
              map of each type-4 trial; a map of the time BETWEEN trials built
              from the RESEARCHER position (the rat is carried then, so its own
              tracker holds one position); rate maps before and after the 2nd
              special (type-4/5) trial

  On every spike-on-path panel the trajectory is broken at teleports and at time
  gaps, so trials are never joined by a line the animal did not walk, and spikes
  are jittered in proportion to the local firing rate (SPIKE_JITTER_M) so a place
  field reads as a cloud instead of a pile of overlapping dots.

Cell-type rule (good units only):
    firing rate > 10 Hz                        -> interneuron
    else, peak half-width > 0.425 ms           -> (putative) pyramidal
    else                                       -> interneuron

Usage:
    python visualize_nwb.py --output_folder <op_folder> [--bins 40x25] [--smooth 1.5]
"""

import sys
import argparse
import traceback
from datetime import timezone
from pathlib import Path

from session_prefix import file_prefix

import numpy as np
import pandas as pd
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.backends.backend_pdf import PdfPages
from scipy.ndimage import gaussian_filter, gaussian_filter1d, label

from pynwb import NWBHDF5IO

# Shared metric functions + thresholds (same code that step u persists into the
# NWB), so displayed and stored values are identical. See spike_metrics.py.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))      # src/, for tools.session_geometry
sys.path.insert(0, str(Path(__file__).resolve().parent))
from spike_metrics import (  # noqa: E402
    waveform_metrics, autocorrelogram, acg_tau_rise, classify_cell_type,
    TROUGH_PEAK_THRESH_S, ACG_TAU_RISE_THRESH_MS, RATE_THRESH_HZ)

# --- spatial frame (plot_trials.py convention) ---
# Pixel -> metre scaling and the fixed maze frame, copied from plot_trials.py so
# rate maps share its coordinate system. Positions divided by these give metres;
# the maze then lives in the fixed MAZE_EXTENT box (metres), identical for every
# session/trial so all spatial panels are directly comparable.
SCALE_X = 2352 / 2 / 9
SCALE_Y = 1424 / 2 / 5
MAZE_EXTENT = (0.0, 9.0, 0.0, 5.0)
_OP_FOLDER = None              # the session these values belong to (use_session)


def use_session(op_folder):
    """Scale, extent and nodes of this session. A session tracked on the 12 separate cameras
    has its own (tools/session_geometry.py); all others keep the values above."""
    global SCALE_X, SCALE_Y, MAZE_EXTENT, _OP_FOLDER, _MAZE_EDGES
    from tools import session_geometry
    SCALE_X, SCALE_Y, w, h = session_geometry.scale(op_folder)
    MAZE_EXTENT = (0.0, w, 0.0, h)
    _OP_FOLDER, _MAZE_EDGES = op_folder, None

# Spikes on the path are displaced by a Gaussian scaled to the local firing rate,
# so a place field reads as a cloud rather than as an unreadable pile of dots on
# one stretch of trajectory. Metres at the cell's peak rate; 0 disables it.
SPIKE_JITTER_M = 0.06


# ------------------------------------------------------------
#                 locating inputs
# ------------------------------------------------------------
def find_nwb_file(output_folder):
    """The session's NWB file. Every step starts here, so the scale of the session is set here too."""
    op = Path(output_folder)
    use_session(op)
    # skip *.tmp.nwb and macOS AppleDouble sidecars ("._*.nwb", not valid HDF5)
    _ok = lambda p: not p.name.endswith(".tmp.nwb") and not p.name.startswith("._")
    cands = [p for p in sorted(op.glob("*.nwb")) if _ok(p)]
    if cands:
        return cands[0]
    cands = [p for p in sorted(op.glob("**/*.nwb")) if _ok(p)]
    return cands[0] if cands else None


def find_phy_folders(output_folder):
    op = Path(output_folder)
    if (op / "params.py").exists():
        return [op]
    phys = sorted(op.glob("*_sorting_output/phy_export"))
    if not phys:
        phys = sorted(op.glob("*/phy_export"))
    if not phys and (op / "phy_export").exists():
        phys = [op / "phy_export"]
    return phys


def _read_phy_params(phy_folder):
    ns = {}
    exec((Path(phy_folder) / "params.py").read_text(), {}, ns)
    return {k: v for k, v in ns.items() if not k.startswith("__")}


# ------------------------------------------------------------
#                 loading NWB content
# ------------------------------------------------------------
# Units-table columns holding the INDIVIDUAL spike waveforms written by step u
# (up to 1000 spikes per unit). They are by far the biggest part of the table
# (~0.2 GB per session, gzip-compressed), and no analysis step reads them.
PER_SPIKE_WAVEFORM_COLUMNS = {"waveforms", "waveforms_spike_index",
                              "waveforms_channel_ids"}


def read_units_table(nwb):
    """The NWB Units table as a pandas DataFrame, without the per-spike waveforms.

    A plain nwb.units.to_dataframe() decompresses every stored spike waveform
    and turns each one into a Python object — slow and memory-hungry, and
    step b does it dozens of times per session. Columns that do not exist
    (older NWBs) are simply ignored by `exclude`.
    """
    return nwb.units.to_dataframe(exclude=PER_SPIKE_WAVEFORM_COLUMNS)


def load_position(nwb, series=None):
    """Return (x, y, t) in session-relative seconds for one tracked body, or None.

    `series` picks a named SpatialSeries ('Rat', 'Researcher', ...); the default
    keeps the historical behaviour of preferring 'Rat' and falling back to the
    first series present.
    """
    try:
        pos = nwb.processing["Behavior"]["Position"]
    except Exception:
        return None
    ss = pos.spatial_series
    if series is not None:
        if series not in ss:
            return None
        key = series
    else:
        # Prefer a series literally named 'Rat'; else the first one.
        key = "Rat" if "Rat" in ss else next(iter(ss), None)
    if key is None:
        return None
    s = ss[key]
    xy = np.asarray(s.data[:], dtype=float)
    t = np.asarray(s.timestamps[:], dtype=float)
    if xy.ndim != 2 or xy.shape[1] < 2 or not np.isfinite(xy).any():
        return None
    x, y = xy[:, 0], xy[:, 1]
    order = np.argsort(t)
    return x[order], y[order], t[order]


def inter_trial_windows(trials, t_min, t_max, min_gap_s=3.0):
    """The [t0, t1] windows BETWEEN trials — when the rat is out of the maze.

    The animal is carried back to the next start island between trials, so its own
    tracker holds one position for the whole gap. The researcher IS tracked then,
    which is what makes an inter-trial map possible at all.

    Includes the lead-in before the first trial and the tail after the last one.
    Gaps shorter than `min_gap_s` are dropped as trial-boundary jitter.
    """
    spans = sorted((float(t0), float(t1)) for (_tt, _g, _s, t0, t1) in trials)
    gaps, prev = [], float(t_min)
    for a, b in spans:
        if a - prev >= min_gap_s:
            gaps.append((prev, a))
        prev = max(prev, b)
    if float(t_max) - prev >= min_gap_s:
        gaps.append((prev, float(t_max)))
    return gaps


def fill_short_gaps(x, y, t, max_gap_s=0.10):
    """Interpolate across brief tracking dropouts, leaving long ones as NaN.

    The Researcher series drops roughly one frame in six, so its longest unbroken
    run is ~5 frames. Anything that segments on NaN then sees only 0.17 s
    fragments: smoothing windows never fill, speed is computed across the holes,
    and a researcher standing still for half a minute looks like constant motion.
    Bridging only the short holes restores the real runs without inventing data
    across a genuine loss of tracking.
    """
    x = np.asarray(x, float).copy()
    y = np.asarray(y, float).copy()
    t = np.asarray(t, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or ok.all():
        return x, y
    idx = np.flatnonzero(ok)
    # only bridge holes whose surrounding tracked samples are close in time
    fillable = np.zeros(len(x), dtype=bool)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and (t[b] - t[a]) <= max_gap_s:
            fillable[a + 1:b] = True
    if fillable.any():
        x[fillable] = np.interp(t[fillable], t[ok], x[ok])
        y[fillable] = np.interp(t[fillable], t[ok], y[ok])
    return x, y


def concat_windows(x, y, t, windows, fill_gaps_s=0.10):
    """Samples falling inside any of `windows`, concatenated in time order.

    Rate maps over several disjoint windows are built from this. Short tracking
    dropouts are bridged first (see fill_short_gaps); speed at a window junction is
    computed across the seam and so is meaningless, but that is one sample per
    window out of thousands.
    """
    if not windows:
        return None
    if fill_gaps_s:
        x, y = fill_short_gaps(x, y, t, fill_gaps_s)
    m = np.zeros(len(t), dtype=bool)
    for a, b in windows:
        m |= (t >= a) & (t <= b)
    if m.sum() < 2:
        return None
    return x[m], y[m], t[m]


def _pick_file(op, pat):
    """First op-folder file matching `pat`, skipping macOS AppleDouble sidecars
    ("._*") that glob would otherwise return first."""
    return next((p for p in sorted(Path(op).glob(pat))
                 if not p.name.startswith("._")), None)


def _read_csv_tol(p):
    """read_csv tolerant of the non-UTF-8 bytes (e.g. a degree sign) that some
    framewise CSVs carry in their headers."""
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except (UnicodeDecodeError, ValueError):
            continue
    return pd.read_csv(p, encoding="utf-8", encoding_errors="ignore")


def _first_int(v):
    """First integer in a scalar or comma-list (Start_Nodes may be '224' or
    '224,315'); None if unparseable."""
    try:
        return int(str(v).split(",")[0])
    except (TypeError, ValueError):
        return None


def read_trial_meta(op_folder):
    """Per-trial (type, goal_node, start_node) from RecordingMeta.xlsx, keyed by
    1-based trial number (row order == Trial_Num in the coordinate file). Rows are
    NOT skipped, so numbering stays aligned with the position data's Trial_Num."""
    meta = _pick_file(op_folder, "RecordingMeta.xlsx") or _pick_file(op_folder, "*RecordingMeta.xlsx")
    if meta is None:
        return {}
    try:
        df = pd.read_excel(meta, sheet_name=0)
    except Exception as e:
        print(f"  Could not read RecordingMeta.xlsx ({e}).")
        return {}
    out = {}
    for i, r in enumerate(df.itertuples(index=False), start=1):
        d = r._asdict()
        try:
            ttype = int(d.get("Trial_Type"))
        except (TypeError, ValueError):
            ttype = -1
        goal = int(d["Goal_Node"]) if pd.notna(d.get("Goal_Node")) else None
        start = _first_int(d["Start_Nodes"]) if pd.notna(d.get("Start_Nodes")) else None
        out[i] = (ttype, goal, start)
    return out


def read_trials_raw(op_folder):
    """Per-trial (type, goal_node, start_node, start_unix, end_unix) from
    RecordingMeta.xlsx, in the raw behavioural-sync unix clock. Fallback only —
    that clock is offset (and drifts) relative to the video/position clock, so it
    is not used when the coordinate Trial_Num blocks are available. [] if absent."""
    meta = _pick_file(op_folder, "RecordingMeta.xlsx") or _pick_file(op_folder, "*RecordingMeta.xlsx")
    if meta is None:
        return []
    try:
        df = pd.read_excel(meta, sheet_name=0)
    except Exception as e:
        print(f"  Could not read RecordingMeta.xlsx ({e}).")
        return []
    need = {"Trial_Type", "trial_start_time", "trial_end_time"}
    if not need <= set(df.columns):
        print("  RecordingMeta.xlsx missing Trial_Type/trial_start_time/trial_end_time.")
        return []
    trials = []
    for _, r in df.iterrows():
        if pd.isna(r["trial_start_time"]) or pd.isna(r["trial_end_time"]):
            continue
        try:
            ttype = int(r["Trial_Type"])
        except (TypeError, ValueError):
            ttype = -1
        goal = int(r["Goal_Node"]) if "Goal_Node" in df.columns and pd.notna(r["Goal_Node"]) else None
        start = _first_int(r["Start_Nodes"]) if "Start_Nodes" in df.columns and pd.notna(r["Start_Nodes"]) else None
        trials.append((ttype, goal, start,
                       float(r["trial_start_time"]), float(r["trial_end_time"])))
    return trials


def frame_to_seconds(op_folder):
    """{frame_number: seconds} from the framewise-seconds CSV ('Seconds From
    Creation'), which IS the clock the NWB position/spike timestamps use.
    The tracker renames stitched_framewise_seconds.csv to
    <date>_Rat<N>_framewise_seconds.csv at the end of a run, so match both.
    None if unavailable."""
    st = _pick_file(op_folder, "*framewise_seconds.csv")
    if st is None:
        return None
    try:
        df = _read_csv_tol(st)
    except Exception as e:
        print(f"  Could not read stitched_framewise_seconds.csv ({e}).")
        return None
    fcol = next((c for c in df.columns if "frame" in c.lower()), None)
    scol = next((c for c in df.columns if "second" in c.lower()), None)
    if fcol is None or scol is None:
        return None
    frames = pd.to_numeric(df[fcol], errors="coerce")
    secs = pd.to_numeric(df[scol], errors="coerce")
    ok = frames.notna() & secs.notna()
    return dict(zip(frames[ok].astype(int), secs[ok].astype(float)))


def build_trials(op_folder, nwb_start, t_min, t_max):
    """Per-trial (type, goal_node, start_node, t0, t1) on the NWB seconds clock.

    Trial windows come from the coordinate file's Trial_Num blocks mapped to
    seconds via stitched_framewise_seconds.csv — the SAME source plot_trials.py
    uses — so step v's per-trial panels align with the positions/spikes and with
    plot_trials. (RecordingMeta's trial_start/end_time live on the behavioural
    sync clock, which is offset from and drifts against the video clock, so they
    misplace every trial; they are only a last-resort fallback.) Metadata
    (type/goal/start) is joined from RecordingMeta by Trial_Num.
    Falls back to align_trials(read_trials_raw(...)) if the coordinate/seconds
    files are missing."""
    coords = (_pick_file(op_folder, "*Coordinates_Full_with_frames.csv")
              or _pick_file(op_folder, "*Coordinates_Full.csv"))
    f2s = frame_to_seconds(op_folder)
    meta = read_trial_meta(op_folder)
    if coords is not None and f2s is not None:
        try:
            cf = _read_csv_tol(coords)
        except Exception as e:
            print(f"  Could not read {coords.name} ({e}); falling back to RecordingMeta times.")
            cf = None
        if cf is not None and {"Trial_Num", "Frame_Index"} <= set(cf.columns):
            sec = pd.to_numeric(cf["Frame_Index"], errors="coerce").map(f2s)
            tnum = pd.to_numeric(cf["Trial_Num"], errors="coerce")
            trials = []
            for k, grp in sec.groupby(tnum):
                g = grp.dropna()
                if g.empty:
                    continue
                tt, goal, start = meta.get(int(k), (-1, None, None))
                trials.append((tt, goal, start, float(g.min()), float(g.max())))
            if trials:
                trials.sort(key=lambda r: r[3])
                return trials
            print("  No Trial_Num blocks resolved to seconds; falling back to RecordingMeta times.")
    return align_trials(read_trials_raw(op_folder), nwb_start, t_min, t_max)


def align_trials(raw_trials, nwb_start, t_min, t_max):
    """Fallback: convert raw-unix RecordingMeta trials to session-relative seconds
    when the coordinate Trial_Num blocks are unavailable. Recovers the relative
    zero from session_start_time, trying both the aware and tz-replaced readings
    and keeping whichever lands the most trials inside [t_min, t_max].
    Returns [(type, goal_node, start_node, t0_rel, t1_rel), ...]."""
    if not raw_trials:
        return []
    cands = []
    try:
        cands.append(nwb_start.timestamp())                                  # fixed NWBs
    except Exception:
        pass
    try:
        cands.append(nwb_start.replace(tzinfo=timezone.utc).timestamp())     # legacy NWBs
    except Exception:
        pass
    if not cands:
        return []
    in_range = lambda off: sum(1 for (_tt, _g, _s, s, e) in raw_trials if t_min <= s - off <= t_max)
    off = max(cands, key=in_range)
    return [(tt, g, sn, s - off, e - off) for (tt, g, sn, s, e) in raw_trials]


def load_nodes():
    """{node_id: (x_m, y_m)} maze-node coordinates (metres, plot_trials frame),
    of the session chosen with use_session (default: src/tools/node_list_new.csv). Used to
    mark the goal node on trial pages."""
    from tools import session_geometry
    try:
        df = session_geometry.node_table(_OP_FOLDER)
        return {int(r.id): (r.x / SCALE_X, r.y / SCALE_Y) for r in df.itertuples()}
    except Exception:
        return {}


_MAZE_EDGES = None


def _maze_edges(nodes):
    """Adjacent-node line segments (metres) for the faint hexmaze background —
    pairs of nodes within ~1.35x the median nearest-neighbour spacing. Cached."""
    global _MAZE_EDGES
    if _MAZE_EDGES is not None:
        return _MAZE_EDGES
    _MAZE_EDGES = []
    pts = np.array(list(nodes.values())) if nodes else np.empty((0, 2))
    if len(pts) >= 2:
        d = np.sqrt(((pts[:, None] - pts[None, :]) ** 2).sum(-1))
        np.fill_diagonal(d, np.inf)
        thr = 1.35 * float(np.median(d.min(axis=1)))
        _MAZE_EDGES = [(pts[i], pts[j]) for i, j in np.argwhere(np.triu(d <= thr, 1))]
    return _MAZE_EDGES


def draw_maze(ax, nodes):
    """Faint hexmaze in the background: node-to-node corridors + node dots, so the
    maze layout is visible even where the cell/trajectory has no data."""
    if not nodes:
        return
    for p1, p2 in _maze_edges(nodes):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="0.82", lw=0.6, zorder=0)
    pts = np.array(list(nodes.values()))
    ax.scatter(pts[:, 0], pts[:, 1], s=3, c="0.72", zorder=0)


def place_field_mask(rate, frac=0.5):
    """Boolean mask of a cell's main place field: the connected region of bins
    >= frac*peak that contains the peak bin. None if no field."""
    if rate is None or not rate.count():
        return None
    peak = float(np.ma.max(rate))
    if peak <= 0:
        return None
    binary = rate.filled(0) >= frac * peak
    lab, n = label(binary)
    if n == 0:
        return None
    iy, ix = np.unravel_index(np.ma.argmax(rate), rate.shape)
    pk = lab[iy, ix]
    if pk == 0:
        sizes = np.bincount(lab.ravel())
        sizes[0] = 0
        pk = int(np.argmax(sizes))
    return lab == pk


def place_fields(rate, field_frac=0.5, min_peak_hz=0.5, min_field_bins=6):
    """List of boolean masks, one per place field: connected regions >= field_frac
    * peak with >= min_field_bins bins and an in-field peak >= min_peak_hz. A cell
    can have several fields (large maze)."""
    if rate is None or not rate.count():
        return []
    lam = rate.filled(0.0)
    peak = float(lam.max())
    if peak <= 0:
        return []
    labmap, ncc = label((lam >= field_frac * peak) & ~np.ma.getmaskarray(rate))
    fields = []
    for c in range(1, ncc + 1):
        comp = labmap == c
        if comp.sum() >= min_field_bins and lam[comp].max() >= min_peak_hz:
            fields.append(comp)
    return fields


def place_field_metrics(x, y, t, spike_times, extent, bins, dt, sigma, speed_thresh,
                        goal_xy=None, t0=None, t1=None,
                        field_frac=0.5, min_peak_hz=0.5, min_field_bins=6):
    """Place-coding metrics for one cell over a window (defaults: a place field is
    a connected region >= 50% of the peak, >= 6 bins ~ a 15 cm field at 5 cm bins,
    with an in-field peak >= 0.5 Hz; a cell CAN have several fields on this large
    maze):
      n_fields      : # place fields = connected regions >= field_frac*peak with
                      >= min_field_bins bins and an in-field peak >= min_peak_hz
      spatial_info  : Skaggs spatial information (bits/spike)
      selectivity   : peak rate / mean rate
      field_goal_m  : mean distance (m) from each field's centroid to the goal node
    Returns (metrics_dict, rate, extent)."""
    rate, occ, ext = make_rate_map(x, y, t, spike_times, extent, bins, dt, sigma,
                                   t0=t0, t1=t1, speed_thresh=speed_thresh, return_occ=True)
    nan = {"n_fields": 0, "spatial_info": np.nan, "selectivity": np.nan,
           "field_goal_m": np.nan, "field_goal_largest_m": np.nan,
           "field_goal_2ndlargest_m": np.nan, "field_goal_smallest_m": np.nan,
           "peak": 0.0}
    if rate is None or not rate.count():
        return nan, rate, ext
    lam = rate.filled(0.0)
    p_occ = occ.filled(0.0)
    tot = p_occ.sum()
    if tot <= 0:
        return nan, rate, ext
    p = p_occ / tot
    lam_mean = float((p * lam).sum())
    peak = float(lam.max())
    if lam_mean <= 0:
        return {**nan, "peak": peak}, rate, ext
    # Skaggs spatial information (bits/spike)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = lam / lam_mean
        terms = np.where(lam > 0, p * ratio * np.log2(np.where(ratio > 0, ratio, 1.0)), 0.0)
    spatial_info = float(np.nansum(terms))
    selectivity = peak / lam_mean
    # all place fields + centroids (a cell can have several on this large maze)
    fields = place_fields(rate, field_frac, min_peak_hz, min_field_bins)
    ny, nx = rate.shape
    dists, sizes = [], []
    n_fields = len(fields)
    for comp in fields:
        iy, ix = np.where(comp)
        cx = ext[0] + (ix.mean() + 0.5) * (ext[1] - ext[0]) / nx
        cy = ext[2] + (iy.mean() + 0.5) * (ext[3] - ext[2]) / ny
        sizes.append(int(comp.sum()))
        dists.append(float(np.hypot(cx - goal_xy[0], cy - goal_xy[1]))
                     if goal_xy is not None else np.nan)
    # per-field distances ranked by field size (bins): largest / 2nd-largest / smallest
    largest = second = smallest = np.nan
    if dists and goal_xy is not None:
        order = np.argsort(sizes)[::-1]          # descending by size
        largest = dists[order[0]]
        second = dists[order[1]] if len(order) >= 2 else np.nan
        smallest = dists[order[-1]]              # smallest field
    return ({"n_fields": n_fields, "spatial_info": spatial_info,
             "selectivity": selectivity,
             "field_goal_m": float(np.nanmean(dists)) if np.any(np.isfinite(dists)) else np.nan,
             "field_goal_largest_m": largest,
             "field_goal_2ndlargest_m": second,
             "field_goal_smallest_m": smallest,
             "peak": peak}, rate, ext)


# ------------------------------------------------------------
#                 speed – firing-rate correlation
# ------------------------------------------------------------
def speed_and_fr(x, y, t, spike_times, dt, t0=None, t1=None,
                 fr_sigma_s=0.25, speed_cap=0.6):
    """Per-position-sample running speed (m/s) and smoothed instantaneous firing
    rate (Hz), aligned, over [t0,t1]. Both Gaussian-smoothed (~fr_sigma_s). Speed
    is clipped to speed_cap m/s (>0.6 m/s treated as 0.6). Returns (speed, fr)."""
    if t0 is not None:
        m = (t >= t0) & (t <= t1)
        x, y, t = x[m], y[m], t[m]
        spike_times = spike_times[(spike_times >= t0) & (spike_times <= t1)]
    if t.size < 5:
        return None, None
    speed = np.zeros_like(x, dtype=float)
    dts = np.diff(t)
    speed[1:] = np.hypot(np.diff(x), np.diff(y)) / np.where(dts > 0, dts, np.inf)
    speed = np.clip(speed, 0, speed_cap)
    counts, _ = np.histogram(spike_times, bins=np.append(t, t[-1] + dt))
    fr = counts.astype(float) / dt
    sig = max(1.0, fr_sigma_s / dt)
    fr = gaussian_filter1d(fr, sig)
    speed = gaussian_filter1d(speed, sig)
    ok = np.isfinite(speed) & np.isfinite(fr)
    return speed[ok], fr[ok]


def speed_score(speed, fr):
    """Speed score = Pearson correlation between running speed and firing rate."""
    if speed is None or len(speed) < 5 or np.std(speed) == 0 or np.std(fr) == 0:
        return np.nan
    return float(np.corrcoef(speed, fr)[0, 1])


def _plot_speed_tuning(ax, speed, fr, title, color="tab:cyan"):
    """Scatter of speed vs firing rate (10% subsample) + sliding-window 25/50/75
    percentile lines, annotated with the speed score r."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if speed is None or len(speed) < 5:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=8)
        return
    vmax = float(np.nanmax(speed))
    bins_c = np.arange(0, vmax, 0.04) if vmax > 0.04 else np.array([0.0])
    win = 0.04 * 1.5
    p25, p50, p75 = [], [], []
    for c in bins_c:
        s = fr[(speed >= c - win) & (speed <= c + win)]
        q = np.quantile(s, [0.25, 0.5, 0.75]) if s.size else (np.nan, np.nan, np.nan)
        p25.append(q[0]); p50.append(q[1]); p75.append(q[2])
    # seeded: the same 10 % of the points each run, so a re-run gives the same page
    idx = np.random.default_rng(0).integers(0, len(speed), size=int(np.ceil(len(speed) * 0.1)))
    ax.scatter(speed[idx], fr[idx], s=2, edgecolors="white", facecolors=color,
               linewidths=0.1, alpha=0.15)
    ax.plot(bins_c, p50, "k.", markersize=2)
    ax.plot(bins_c, p25, "k-", lw=0.8)
    ax.plot(bins_c, p75, "k-", lw=0.8)
    ax.text(0.95, 0.95, f"r = {speed_score(speed, fr):.2f}", ha="right", va="top",
            transform=ax.transAxes, fontsize=8)
    ax.set_xlabel("Speed (m/s)", fontsize=7)
    ax.set_ylabel("Firing rate (Hz)", fontsize=7)
    ax.set_title(title, fontsize=8)


def _speed_page(pdf, x, y, t, spike_times, dt, windows, cid, color):
    """One page of speed–firing-rate tuning panels, one per (label, t0, t1)."""
    ncols = 3
    nrows = int(np.ceil(len(windows) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11.69, 3.4 * nrows + 0.6),
                             squeeze=False)
    for k, (label, t0, t1) in enumerate(windows):
        sp, fr = speed_and_fr(x, y, t, spike_times, dt, t0=t0, t1=t1)
        _plot_speed_tuning(axes[k // ncols][k % ncols], sp, fr, label, color=color)
    for k in range(len(windows), nrows * ncols):
        axes[k // ncols][k % ncols].axis("off")
    fig.suptitle(f"Unit {cid} — speed–firing-rate correlation", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig); plt.close(fig)


@lru_cache(maxsize=4)
def _phy_spike_arrays(phy):
    """(cluster of each spike, its time in s, its amplitude) of a phy folder.

    Read once per folder and kept: load_amplitudes is called for every unit, and
    reading these three whole-recording files again each time (from the share,
    for a hundred units) was most of step v's waiting."""
    phy = Path(phy)
    fs = float(_read_phy_params(phy)["sample_rate"])
    clusters = np.load(phy / "spike_clusters.npy").astype("int64").flatten()
    amps = np.load(phy / "amplitudes.npy").astype(float).flatten()
    times = np.load(phy / "spike_times.npy").astype("int64").flatten() / fs
    return clusters, times, amps


def load_amplitudes(phy, cluster_id):
    """Per-spike (time_sec, amplitude) for one curated cluster, from the phy
    amplitudes.npy. Returns (None, None) if unavailable."""
    phy = Path(phy)
    amp_f = phy / "amplitudes.npy"
    st_f = phy / "spike_times.npy"
    sc_f = phy / "spike_clusters.npy"
    if not (amp_f.exists() and st_f.exists() and sc_f.exists()):
        return None, None
    try:
        clusters, all_times, all_amps = _phy_spike_arrays(phy)
        mask = clusters == int(cluster_id)
        if not mask.any():
            return None, None
        amps = all_amps[mask]
        times = all_times[mask]
        order = np.argsort(times)
        return times[order], amps[order]
    except Exception:
        return None, None


# ------------------------------------------------------------
#                 rate maps
# ------------------------------------------------------------
def make_rate_map(x, y, t, spike_times, extent, bins, dt, sigma,
                  t0=None, t1=None, speed_thresh=0.0, return_occ=False):
    """Firing-rate (place-field) map, Hz: binned spike counts / occupancy, EXACTLY
    the plot_trials.py occupancy convention (count * dt seconds per bin), and
    masked to bins the animal actually visited (occupancy > 0) so nothing is drawn
    off the maze path. Optional speed gating (only samples/spikes with speed >
    speed_thresh, in position-units/s) mirrors plot_trials' "Speed > N" maps.

    x,y,t   : animal position (session-relative seconds), t ascending
    extent  : (xmin, xmax, ymin, ymax) in position (pixel) units
    bins    : (nx, ny)
    returns : (rate 2D [ny, nx] masked to visited bins, extent) or (None, extent)
    """
    xmin, xmax, ymin, ymax = extent
    nx, ny = bins
    rng = [[xmin, xmax], [ymin, ymax]]

    if t0 is not None:
        m = (t >= t0) & (t <= t1)
        x, y, t = x[m], y[m], t[m]
        spike_times = spike_times[(spike_times >= t0) & (spike_times <= t1)]
    good = np.isfinite(x) & np.isfinite(y)
    x, y, t = x[good], y[good], t[good]
    if x.size < 2:
        return (None, None, extent) if return_occ else (None, extent)

    # speed (position units / s), aligned to each position sample
    speed = np.zeros_like(x)
    if x.size > 1:
        d = np.hypot(np.diff(x), np.diff(y))
        dts = np.diff(t)
        speed[1:] = d / np.where(dts > 0, dts, np.inf)
    move = speed > speed_thresh if speed_thresh > 0 else np.ones_like(x, dtype=bool)

    # occupancy (seconds per bin) from moving samples — plot_trials convention
    occ, _, _ = np.histogram2d(x[move], y[move], bins=[nx, ny], range=rng)
    occ = occ.T * dt
    occ_raw = occ.copy()   # unsmoothed seconds/bin, for spatial-information p(bin)

    # spike positions (interpolated onto the trajectory), speed-gated the same way
    if spike_times.size:
        sx = np.interp(spike_times, t, x, left=np.nan, right=np.nan)
        sy = np.interp(spike_times, t, y, left=np.nan, right=np.nan)
        sv = np.interp(spike_times, t, speed, left=0.0, right=0.0)
        ok = np.isfinite(sx) & np.isfinite(sy)
        if speed_thresh > 0:
            ok &= sv > speed_thresh
        spk, _, _ = np.histogram2d(sx[ok], sy[ok], bins=[nx, ny], range=rng)
        spk = spk.T
    else:
        spk = np.zeros_like(occ)

    visited = occ > 0            # bins the animal actually entered
    if sigma and sigma > 0:      # optional light smoothing, kept ON the path only
        occ = gaussian_filter(occ, sigma)
        spk = gaussian_filter(spk, sigma)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(occ > 0, spk / occ, 0.0)
    rate = np.ma.masked_where(~visited, rate)   # draw ONLY on visited bins
    if return_occ:
        return rate, np.ma.masked_where(~visited, occ_raw), extent
    return rate, extent


def _draw_map(ax, rate, extent, title, vmax=None, nodes=None):
    """Draw a rate map. `vmax` sets the colour-scale ceiling; when None it falls
    back to 75% of this map's own peak. `nodes` draws the faint hexmaze behind the
    map (shows through the transparent, unvisited bins)."""
    ax.set_xticks([]); ax.set_yticks([])
    if nodes:
        draw_maze(ax, nodes)
    if rate is None:
        ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[3], extent[2])
        if not nodes:
            ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=8)
        return
    peak = float(np.ma.max(rate)) if rate.count() else 0.0
    if vmax is None:
        vmax = 0.75 * peak if peak > 0 else None
    # Draw the array in true data coords (origin='lower': row 0 = ymin) then invert
    # the y-axis exactly like the spike-on-path panels (camera y grows downward),
    # so the maze AND any goal-node marker line up between the two panels.
    im = ax.imshow(rate, origin="lower", extent=extent, aspect="equal",
                   cmap="jet", interpolation="nearest", vmin=0, vmax=vmax)
    ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[3], extent[2])
    ax.set_title(f"{title}\npeak {peak:.1f} Hz", fontsize=8)
    return im


def _mark_goal_start(ax, goal_xy, start_xy):
    if goal_xy is not None:
        ax.scatter(*goal_xy, marker="*", s=260, c="gold", edgecolors="k",
                   linewidths=0.8, zorder=5, label="goal")
    if start_xy is not None:
        ax.scatter(*start_xy, marker="o", s=90, facecolor="none", edgecolors="lime",
                   linewidths=1.8, zorder=5, label="start")


def break_path(x, y, t, max_step_m=0.45, max_gap_s=1.0):
    """Trajectory with NaN inserted wherever it should not be drawn as one line.

    Two things break it: a tracking teleport (a step no rat could make), and a time
    gap. Without this a single ax.plot joins the end of one trial to the start of
    the next — the rat was carried between them, so the straight line it draws
    across the maze is not a path the animal ever took.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    t = np.asarray(t, float)
    if x.size < 2:
        return x, y
    cut = np.flatnonzero((np.hypot(np.diff(x), np.diff(y)) > max_step_m)
                         | (np.diff(t) > max_gap_s)) + 1
    return np.insert(x, cut, np.nan), np.insert(y, cut, np.nan)


def _rate_at(rate, extent, px, py):
    """Rate-map value under each point, as a fraction of the map's peak."""
    if rate is None or not np.ma.count(rate):
        return np.zeros(len(px))
    filled = rate.filled(0.0) if np.ma.isMaskedArray(rate) else np.asarray(rate)
    peak = float(filled.max())
    if peak <= 0:
        return np.zeros(len(px))
    ny, nx = filled.shape
    x0, x1, y0, y1 = extent
    ix = np.clip(((px - x0) / (x1 - x0) * nx).astype(int), 0, nx - 1)
    iy = np.clip(((py - y0) / (y1 - y0) * ny).astype(int), 0, ny - 1)
    return filled[iy, ix] / peak


def plot_spike_path(ax, x, y, t, spike_times, title, extent, t0=None, t1=None,
                    goal_xy=None, start_xy=None, nodes=None,
                    rate=None, jitter_m=0.0, rng=None):
    """Classic spike-on-trajectory plot: grey path + red spikes at the animal's
    position when each spike occurred. Restricted to [t0,t1] when given. All panels
    share `extent`. `nodes` draws the faint hexmaze behind; `goal_xy` marks the goal
    node (gold star) and `start_xy` the trial's start node (green ring).

    With `rate` and `jitter_m`, each spike is displaced by a Gaussian whose width
    scales with the local firing rate, so where the cell fires hardest the spikes
    bloom into a cloud instead of piling onto the same centimetre of path. The
    displacement is cosmetic — it never touches the rate map or any metric.
    """
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[3], extent[2])   # inverted: camera y grows downward
    if nodes:
        draw_maze(ax, nodes)
    if t0 is not None:
        m = (t >= t0) & (t <= t1)
        x, y, t = x[m], y[m], t[m]
        spike_times = spike_times[(spike_times >= t0) & (spike_times <= t1)]
    if x.size < 2:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=8)
        _mark_goal_start(ax, goal_xy, start_xy)
        return
    bx, by = break_path(x, y, t)
    ax.plot(bx, by, color="0.5", lw=0.4, zorder=1)
    if spike_times.size:
        sx = np.interp(spike_times, t, x, left=np.nan, right=np.nan)
        sy = np.interp(spike_times, t, y, left=np.nan, right=np.nan)
        if jitter_m > 0 and rate is not None:
            ok = np.isfinite(sx) & np.isfinite(sy)
            if ok.any():
                rng = np.random.default_rng(0) if rng is None else rng
                sigma = jitter_m * _rate_at(rate, extent, sx[ok], sy[ok])
                sx[ok] = sx[ok] + rng.normal(0, 1, ok.sum()) * sigma
                sy[ok] = sy[ok] + rng.normal(0, 1, ok.sum()) * sigma
        ax.scatter(sx, sy, s=4, c="red", alpha=0.5, edgecolors="none", zorder=2)
    _mark_goal_start(ax, goal_xy, start_xy)
    ax.set_title(f"{title}\n{int(spike_times.size)} spk", fontsize=8)


# ------------------------------------------------------------
#                 the visualiser
# ------------------------------------------------------------
def visualize(output_folder, bin_cm=5.0, sigma=2.0, speed=0.05,
              theta_events=True, units_sel=None, config=None):
    nwb_path = find_nwb_file(output_folder)
    if nwb_path is None:
        print(f"No .nwb under '{output_folder}' (run steps w/u first). Skipping.")
        return
    phys = find_phy_folders(output_folder)
    phy = phys[0] if phys else None
    # A unit's amplitudes come from ITS OWN phy folder: with several recordings
    # sorted in one op folder the cluster ids start again in each, so reading
    # them all from the first folder showed another unit's amplitudes.
    phy_of_group = {p.parent.name: p for p in phys}

    out_dir = Path(output_folder) / "visualization"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"NWB: {nwb_path}")
    io = NWBHDF5IO(str(nwb_path), mode="r", load_namespaces=True)
    try:
        nwb = io.read()
        if nwb.units is None or len(nwb.units.id) == 0:
            print("NWB has no Units table — nothing to visualize.")
            return

        udf = read_units_table(nwb)
        has_wf = "waveform_mean" in udf.columns
        pos = load_position(nwb)
        if pos is None:
            # e.g. an NWB that step 8 created and step 4 never wrote the behaviour
            # into: each unit PDF is then only its first page
            print("  WARNING: no Position data in the NWB — rate maps, place fields, "
                  "speed and trial pages will be skipped (only page 1 per unit). "
                  "Run step 4 for this session first, then step v again.")
        else:
            # to metres in the plot_trials frame (px / SCALE), so bins are physical
            _px, _py, _t = pos
            pos = (_px / SCALE_X, _py / SCALE_Y, _t)

        # Between trials the rat is carried out of the maze, so its own tracker
        # holds a single position for the whole gap. The researcher is tracked
        # then, so an inter-trial map is built from that series instead.
        res_pos = load_position(nwb, series="Researcher")
        if res_pos is not None:
            _rx, _ry, _rt = res_pos
            res_pos = (_rx / SCALE_X, _ry / SCALE_Y, _rt)
            _finite = int(np.isfinite(res_pos[0]).sum())
            print(f"  researcher series: {_finite} tracked samples "
                  f"({100 * _finite / max(len(res_pos[0]), 1):.0f}%)")
        else:
            print("  no 'Researcher' series — inter-trial maps will be skipped.")
        # firing rate + classification for every unit
        extent = MAZE_EXTENT                       # fixed metre frame (0..9, 0..5)
        bin_m = bin_cm / 100.0
        bins = (max(5, int(round((extent[1] - extent[0]) / bin_m))),   # nx
                max(5, int(round((extent[3] - extent[2]) / bin_m))))   # ny
        if pos is not None:
            x, y, t = pos
            duration = float(t.max() - t.min()) or 1.0
            dt = float(np.median(np.diff(t))) if t.size > 1 else 1.0 / 30
        else:
            duration, dt = 1.0, 1.0 / 30
        print(f"  spatial: {bin_cm:g} cm bins ({bins[0]}x{bins[1]}), smooth {sigma:g} bin, "
              f"speed gate {speed:g} m/s")

        ql = udf["quality_label"].astype(str) if "quality_label" in udf else \
            pd.Series("good", index=udf.index)

        # Prefer the metrics + cell_type that step u persisted into the NWB (same
        # spike_metrics code), so displayed == stored. Recompute only for older
        # NWBs written before step u added them.
        stored = all(c in udf.columns for c in
                     ("cell_type", "acg_tau_rise_ms", "trough_to_peak_s", "peak_half_width_s"))
        if "firing_rate_hz" not in udf.columns:
            nspk = udf["num_spikes"].astype(float) if "num_spikes" in udf else \
                pd.Series([len(nwb.units["spike_times"][i]) for i in range(len(udf))], index=udf.index)
            udf["firing_rate_hz"] = nspk / duration
        if stored:
            print("  using unit metrics + cell_type stored by step u.")
        else:
            print("  recomputing unit metrics (NWB predates step-u metrics)...")
            fs = 30000.0
            if phy is not None:
                try:
                    fs = float(_read_phy_params(phy)["sample_rate"])
                except Exception:
                    pass
            phw = pd.Series(np.nan, index=udf.index)
            p2t = pd.Series(np.nan, index=udf.index)
            thw = pd.Series(np.nan, index=udf.index)
            tau = pd.Series(np.nan, index=udf.index)
            for i, (uid, r) in enumerate(udf.iterrows()):
                if has_wf:
                    mm = waveform_metrics(r["waveform_mean"], fs)
                    phw.iloc[i] = mm.get("peak_half_width_s", np.nan)
                    p2t.iloc[i] = mm.get("peak_to_trough_s", np.nan)
                    thw.iloc[i] = mm.get("trough_half_width_s", np.nan)
                if ql.iloc[i] == "good":
                    tau.iloc[i] = acg_tau_rise(np.asarray(r["spike_times"], dtype=float))
            udf["peak_half_width_s"] = phw
            udf["trough_to_peak_s"] = p2t
            udf["trough_half_width_s"] = thw
            udf["acg_tau_rise_ms"] = tau
            fr = udf["firing_rate_hz"]
            narrow_int = p2t <= TROUGH_PEAK_THRESH_S
            wide_int = (p2t > TROUGH_PEAK_THRESH_S) & (tau > ACG_TAU_RISE_THRESH_MS)
            udf["cell_type"] = np.where((fr > RATE_THRESH_HZ) | narrow_int | wide_int,
                                        "interneuron", "pyramidal")

        good = udf[ql == "good"]
        print(f"  {len(udf)} units | good={len(good)} | "
              f"pyr={int((good['cell_type']=='pyramidal').sum())} "
              f"int={int((good['cell_type']=='interneuron').sum())} | waveforms={has_wf}")

        # trials on the position/spike seconds clock, from the coordinate
        # Trial_Num blocks (same source as plot_trials) — see build_trials.
        if pos is not None:
            trials = build_trials(output_folder, nwb.session_start_time,
                                  float(t.min()), float(t.max()))
        else:
            trials = []
        nodes = load_nodes()   # maze-node coords (metres) to mark the goal node

        # per-unit event PETHs + theta phase/precession pages (theta_events.py):
        # session-wide inputs (events, theta phase) prepared ONCE here.
        te_bundle = None
        if theta_events and pos is not None and trials:
            try:
                import theta_events as TE
                # config: the rat's bad channels are never the theta channel
                te_bundle = TE.prepare(output_folder, x, y, t, trials, nodes,
                                       config=config)
            except Exception as e:
                print(f"  [theta-events] preparation failed ({e}); pages skipped.")

        # windows between trials, for the researcher-position maps
        gaps = inter_trial_windows(trials, float(t.min()), float(t.max())) \
            if (pos is not None and trials) else []
        if gaps and res_pos is not None:
            _g = concat_windows(*res_pos, gaps)
            _n = 0 if _g is None else int(np.isfinite(_g[0]).sum())
            print(f"  {len(gaps)} inter-trial gap(s), "
                  f"{sum(b - a for a, b in gaps):.0f} s; researcher tracked in "
                  f"{_n * (dt if _n else 0):.0f} s of them")

        pfx = file_prefix(output_folder)               # rat_sessiondate_ prefix

        # ---- summary.pdf ----
        _write_summary(out_dir / f"{pfx}summary.pdf", udf, good, pos, extent, bins, dt, sigma, speed, nwb, nodes)

        # ---- one PDF per good unit ----
        n_written = 0
        for uid, row in good.iterrows():
            cid = int(row["phy_cluster_id"]) if "phy_cluster_id" in row else int(uid)
            if units_sel and cid not in units_sel:
                continue
            spike_times = np.asarray(row["spike_times"], dtype=float)
            wf = np.asarray(row["waveform_mean"]) if has_wf else None
            unit_phy = phy_of_group.get(str(row.get("sorting_group", "")), phy)
            amp_t, amp_v = load_amplitudes(unit_phy, cid) if unit_phy is not None else (None, None)
            _write_unit_pdf(out_dir / f"{pfx}Unit_{cid}.pdf", row, cid, spike_times, wf,
                            amp_t, amp_v, pos, extent, bins, dt, sigma, speed, trials, nodes,
                            res_pos=res_pos, gaps=gaps, te_bundle=te_bundle)
            n_written += 1
        print(f"  Wrote {pfx}summary.pdf + {n_written} unit PDF(s) to {out_dir}")
    finally:
        io.close()


def _write_summary(path, udf, good, pos, extent, bins, dt, sigma, speed, nwb, nodes=None):
    metric_cols = [c for c in udf.columns if c not in (
        "phy_cluster_id", "sorting_group", "quality_label", "auto_quality_label",
        "spike_times", "waveform_mean", "cell_type", "electrodes")]
    with PdfPages(str(path)) as pdf:
        # Page 1: CellExplorer classification plane (trough-to-peak vs acg_tau_rise)
        # and the firing-rate gate (trough-to-peak vs firing rate).
        cols = {"pyramidal": "#2166ac", "interneuron": "#b2182b"}
        fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.5, 4.6))
        for ct, col in cols.items():
            sub = good[good["cell_type"] == ct]
            axa.scatter(sub["trough_to_peak_s"] * 1e3, sub.get("acg_tau_rise_ms"),
                        s=22, alpha=0.8, c=col, label=f"{ct} (n={len(sub)})")
            axb.scatter(sub["trough_to_peak_s"] * 1e3, sub["firing_rate_hz"],
                        s=22, alpha=0.8, c=col)
        axa.axvline(TROUGH_PEAK_THRESH_S * 1e3, ls="--", c="grey", lw=1)
        axa.axhline(ACG_TAU_RISE_THRESH_MS, ls="--", c="grey", lw=1)
        axa.set_xlabel("trough-to-peak (ms)"); axa.set_ylabel("ACG tau_rise (ms)")
        axa.set_title("CellExplorer classification"); axa.legend(fontsize=7)
        axa.set_xlim(left=0); axa.set_ylim(bottom=0)        # axes start from 0
        axb.axvline(TROUGH_PEAK_THRESH_S * 1e3, ls="--", c="grey", lw=1)
        axb.axhline(RATE_THRESH_HZ, ls="--", c="grey", lw=1)
        axb.set_xlabel("trough-to-peak (ms)"); axb.set_ylabel("firing rate (Hz)")
        axb.set_yscale("log"); axb.set_title("firing-rate gate")   # y log: can't start at 0
        axb.set_xlim(left=0)
        fig.suptitle(f"{nwb.session_description}\nGood units: putative cell type", fontsize=10)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        pdf.savefig(fig); plt.close(fig)

        # Page 2+: quality-metric distributions (good units)
        if metric_cols:
            per = 9
            for start in range(0, len(metric_cols), per):
                chunk = metric_cols[start:start + per]
                fig, axes = plt.subplots(3, 3, figsize=(8.27, 8.0))
                for ax, col in zip(axes.ravel(), chunk):
                    vals = pd.to_numeric(good[col], errors="coerce").dropna()
                    if len(vals):
                        ax.hist(vals, bins=30, color="#4393c3", edgecolor="white")
                    ax.set_title(col, fontsize=8)
                    ax.tick_params(labelsize=6)
                for ax in axes.ravel()[len(chunk):]:
                    ax.axis("off")
                fig.suptitle("Quality-metric distributions (good units)", fontsize=11)
                fig.tight_layout(rect=[0, 0, 1, 0.97])
                pdf.savefig(fig); plt.close(fig)

        # ---- pyramidal place fields ----
        # Overlaying filled fields hid small cells behind big ones and blurred
        # overlaps, so instead: (1) a field-OUTLINE overlay (no occlusion), and
        # (2) small-multiple mini rate maps, one per cell, sorted by spatial info.
        pyr = good[good["cell_type"] == "pyramidal"]
        if pos is None or not len(pyr):
            fig, ax = plt.subplots(figsize=(8.27, 6.0))
            ax.text(0.5, 0.5, "no position data / no pyramidal cells",
                    ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([]); ax.set_yticks([])
            pdf.savefig(fig); plt.close(fig)
        else:
            x, y, t = pos
            cells = []   # (cid, rate, ext, metrics, [all field masks])
            for uid, row in pyr.iterrows():
                st = np.asarray(row["spike_times"], dtype=float)
                m, rate, ext = place_field_metrics(x, y, t, st, extent, bins, dt, sigma, speed)
                cid = int(row["phy_cluster_id"]) if "phy_cluster_id" in row else int(uid)
                cells.append((cid, rate, ext, m, place_fields(rate)))
            # sort by spatial information (best place cells first); NaN last
            cells.sort(key=lambda c: -(c[3]["spatial_info"] if np.isfinite(c[3]["spatial_info"]) else -1e9))

            # (1) outline overlay — ALL fields of each cell, one colour per cell,
            #     cells with most total field area drawn first so small sit on top
            fig, ax = plt.subplots(figsize=(8.27, 6.0))
            draw_maze(ax, nodes)
            ax.plot(x, y, color="0.9", lw=0.3, zorder=0)
            cmap = plt.get_cmap("gist_rainbow")
            order = sorted(range(len(cells)),
                           key=lambda i: -sum(int(f.sum()) for f in cells[i][4]))
            drawn = 0
            handles = []
            for rank, i in enumerate(order):
                cid, rate, ext, m, fields = cells[i]
                if not fields:
                    continue
                col = cmap(rank / max(len(cells) - 1, 1))
                for fmask in fields:                 # draw EVERY field of the cell
                    try:
                        ax.contour(fmask.astype(float), levels=[0.5], extent=ext,
                                   colors=[col], linewidths=1.1, zorder=2)
                    except Exception:
                        pass
                handles.append(Line2D([0], [0], color=col, lw=2,
                                      label=f"u{cid} ({len(fields)})"))
                drawn += 1
            ax.set_xlim(extent[0], extent[1]); ax.set_ylim(extent[3], extent[2])
            ax.set_aspect("equal", "box"); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"Place-field outlines of {drawn} pyramidal cells "
                         f"(ALL fields >=50% peak, one colour per cell)")
            # legend maps each colour -> unit id (n fields); placed outside the maze
            ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
                      fontsize=5, ncol=2, frameon=False, handlelength=1.2,
                      labelspacing=0.3, columnspacing=1.0, title="unit (nF)",
                      title_fontsize=6)
            pdf.savefig(fig, bbox_inches="tight"); plt.close(fig)

            # (2) small multiples — one mini rate map per cell, best-tuned first
            ncols, nrows = 5, 5
            per = ncols * nrows
            for start in range(0, len(cells), per):
                chunk = cells[start:start + per]
                fig, axes = plt.subplots(nrows, ncols, figsize=(8.27, 9.5), squeeze=False)
                for ax, (cid, rate, ext, m, _mask) in zip(axes.ravel(), chunk):
                    si = f"{m['spatial_info']:.2f}" if np.isfinite(m["spatial_info"]) else "n/a"
                    _draw_map(ax, rate, ext, f"u{cid} SI={si} nF={m['n_fields']}", nodes=nodes)
                for ax in axes.ravel()[len(chunk):]:
                    ax.axis("off")
                fig.suptitle("Pyramidal place fields (sorted by spatial info)", fontsize=11)
                fig.tight_layout(rect=[0, 0, 1, 0.97])
                pdf.savefig(fig); plt.close(fig)


def _plot_acg(ax, spike_times, window_s, bin_s, label):
    counts, centres = autocorrelogram(spike_times, window_s, bin_s)
    if counts is not None:
        ax.bar(centres, counts, width=bin_s * 1000.0, color="#555555", align="center")
    else:
        ax.text(0.5, 0.5, "too few spikes", ha="center", va="center", transform=ax.transAxes)
    ax.set_xlim(-window_s * 1000.0, window_s * 1000.0)
    ax.set_title(f"autocorrelogram ({label})", fontsize=8)
    ax.set_xlabel("lag (ms)", fontsize=7); ax.set_ylabel("count", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)


def _pyramidal_epochs(trials, t):
    """Epochs over which to compute place-field metrics + their goal node. If the
    2nd free-roaming (type-4/5) trial is a type-5 GOAL-SWITCH trial, split into
    before/after it (different goals); otherwise one whole-session epoch."""
    specials = [s for s in trials if s[0] in (4, 5)]
    if len(specials) >= 2 and specials[1][0] == 5:
        gb, ga = specials[0][1], specials[1][1]        # goal before / after switch
        s0, s1 = specials[1][3], specials[1][4]        # 2nd-special t0, t1
        return [("before FR2", float(t.min()), s0, gb),
                ("after FR2", s1, float(t.max()), ga)]
    goals = [g for (_tt, g, _sn, _a, _b) in trials if g is not None]
    g = max(set(goals), key=goals.count) if goals else None
    return [("whole", float(t.min()), float(t.max()), g)]


def _write_unit_pdf(path, row, cid, spike_times, wf, amp_t, amp_v,
                    pos, extent, bins, dt, sigma, speed, trials, nodes,
                    res_pos=None, gaps=None, te_bundle=None):
    # Place-field metrics (pyramidal cells only), split before/after a type-5
    # goal-switch free-roaming trial when present.
    pf_lines = []
    if pos is not None and row.get("cell_type") == "pyramidal":
        px, py, pt = pos
        pf_lines.append("place fields (pyr):")
        for lab, e0, e1, g in _pyramidal_epochs(trials, pt):
            m, _, _ = place_field_metrics(px, py, pt, spike_times, extent, bins, dt,
                                          sigma, speed, goal_xy=nodes.get(g), t0=e0, t1=e1)
            si = f"{m['spatial_info']:.2f}" if np.isfinite(m['spatial_info']) else "n/a"
            sel = f"{m['selectivity']:.1f}" if np.isfinite(m['selectivity']) else "n/a"
            d = f"{m['field_goal_m']:.2f}m" if np.isfinite(m['field_goal_m']) else "n/a"
            pf_lines.append(f" {lab} (goal {g}): nF={m['n_fields']} "
                            f"SI={si} sel={sel} d2goal={d}")

    with PdfPages(str(path)) as pdf:
        # ---- Page 1: summary info ----
        fig = plt.figure(figsize=(8.27, 9.0))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
        ax_amp = fig.add_subplot(gs[0, :])
        if amp_t is not None and len(amp_t):
            ax_amp.scatter(amp_t, amp_v, s=2, alpha=0.3, c="#333333", edgecolors="none")
            ax_amp.set_ylabel("amplitude")
        else:
            ax_amp.text(0.5, 0.5, "no phy amplitudes.npy", ha="center", va="center",
                        transform=ax_amp.transAxes)
        ax_amp.set_xlabel("time (s)")
        ax_amp.set_title(f"Unit {cid} — spike amplitude vs time")

        ax_wf = fig.add_subplot(gs[1, 0])
        if wf is not None and np.size(wf):
            w = np.asarray(wf, dtype=float)
            if w.ndim == 1:
                w = w[:, None]
            # waveform_mean is (n_samples, all_channels) but sparse — only this
            # unit's tetrode channels are non-zero. Plot ONLY those, coloured 'cool'.
            # np.ptp(w, axis=0), not w.ptp(axis=0): NumPy 2.0 removed the method.
            active = np.where(np.ptp(w, axis=0) > 1e-6)[0]
            if active.size == 0:
                active = np.arange(w.shape[1])
            cmap_wf = plt.get_cmap("cool")
            for j, ch in enumerate(active):
                ax_wf.plot(w[:, ch], lw=1.2, color=cmap_wf(j / max(len(active) - 1, 1)),
                           label=f"ch{ch}")
            ax_wf.set_title(f"mean waveform template ({len(active)} ch)")
            ax_wf.set_xlabel("sample")
            if len(active) <= 8:
                ax_wf.legend(fontsize=6, ncol=2)
        else:
            ax_wf.text(0.5, 0.5, "no waveform_mean\n(regenerate NWB via r→w→u)",
                       ha="center", va="center", transform=ax_wf.transAxes)
            ax_wf.set_title("mean waveform template")

        ax_txt = fig.add_subplot(gs[1, 1]); ax_txt.axis("off")
        p2t_ms = float(row.get("trough_to_peak_s", np.nan)) * 1e3     # trough-to-peak
        phw_ms = float(row.get("peak_half_width_s", np.nan)) * 1e3
        thw_ms = float(row.get("trough_half_width_s", np.nan)) * 1e3
        tau_rise = float(row.get("acg_tau_rise_ms", np.nan))         # CellExplorer
        tau_str = f"{tau_rise:.2f} ms" if np.isfinite(tau_rise) else "n/a"
        lines = [
            f"cluster id: {cid}",
            f"cell type: {row['cell_type'].upper()}",
            f"quality: {row.get('quality_label', '?')}",
            f"firing rate: {row['firing_rate_hz']:.2f} Hz",
            f"trough-to-peak: {p2t_ms:.3f} ms   (recomputed)",
            f"peak half-width: {phw_ms:.3f} ms",
            f"ACG tau_rise: {tau_str}   (CellExplorer)",
            f"n spikes: {int(row.get('num_spikes', len(spike_times)))}",
            f"SNR: {float(row.get('snr', np.nan)):.2f}",
            "",
            "rule (CellExplorer + FR gate):",
            f" FR>{RATE_THRESH_HZ:.0f}Hz -> interneuron",
            f" else t2p<={TROUGH_PEAK_THRESH_S*1e3:.3f}ms -> narrow int",
            f" else t2p>{TROUGH_PEAK_THRESH_S*1e3:.3f} & tau>{ACG_TAU_RISE_THRESH_MS:.0f}ms -> wide int",
            " else pyramidal",
        ]
        if pf_lines:
            lines += [""] + pf_lines
        ax_txt.text(0.02, 0.98, "\n".join(lines), va="top", ha="left",
                    family="monospace", fontsize=8, transform=ax_txt.transAxes)

        # autocorrelograms: wide (±500 ms, 5 ms bins) and narrow (±20 ms, 0.5 ms bins)
        _plot_acg(fig.add_subplot(gs[2, 0]), spike_times, 0.5, 0.005, "±500 ms, 5 ms bins")
        _plot_acg(fig.add_subplot(gs[2, 1]), spike_times, 0.02, 0.0005, "±20 ms, 0.5 ms bins")

        fig.tight_layout()
        pdf.savefig(fig); plt.close(fig)

        if pos is None:
            return
        x, y, t = pos
        args = (x, y, t, spike_times, extent, bins, dt, sigma, speed)

        # Shared colour scale for EVERY rate map of this unit: 75% of the
        # full-duration peak. Computed once here so per-trial maps are directly
        # comparable in colour to the full-duration map.
        full_rate, _ = make_rate_map(x, y, t, spike_times, extent, bins, dt, sigma,
                                     speed_thresh=speed)
        full_peak = float(np.ma.max(full_rate)) if (full_rate is not None and full_rate.count()) else 0.0
        unit_vmax = 0.75 * full_peak if full_peak > 0 else None

        # ---- one page per window: spike-on-path + its rate map (2 plots) ----
        _spatial_page(pdf, *args, f"Unit {cid} — full duration", vmax=unit_vmax, nodes=nodes)

        for i, (tt, gn, sn, t0, t1) in enumerate(trials):
            _spatial_page(pdf, *args,
                          f"Unit {cid} — trial {i+1}  (type {tt}, goal {gn}, start {sn})",
                          t0=t0, t1=t1, vmax=unit_vmax,
                          goal_xy=nodes.get(gn), start_xy=nodes.get(sn), nodes=nodes)

        # free-roaming (special) trials: the long ~10-min type-4 / type-5 trials.
        # Shown at the end, one page each, named freeroaming 1/2/3 with their type.
        specials = [(tt, gn, sn, t0, t1) for (tt, gn, sn, t0, t1) in trials if tt in (4, 5)]
        for i, (tt, gn, sn, t0, t1) in enumerate(specials):
            _spatial_page(pdf, *args,
                          f"Unit {cid} — freeroaming {i+1} (type {tt}, goal {gn}, start {sn})",
                          t0=t0, t1=t1, vmax=unit_vmax,
                          goal_xy=nodes.get(gn), start_xy=nodes.get(sn), nodes=nodes)

        # ---- between trials, from the RESEARCHER position ----
        # The rat's own tracker holds one position while it is carried between
        # islands, so its map would be a single bin. The researcher is tracked
        # then, and carries the rat, so this is where the animal actually was.
        if res_pos is not None and gaps:
            sel = concat_windows(*res_pos, gaps)
            if sel is not None:
                rx, ry, rt = sel
                _spatial_page(pdf, rx, ry, rt, spike_times, extent, bins, dt, sigma, speed,
                              f"Unit {cid} — between trials (researcher position, "
                              f"{len(gaps)} gaps, {sum(b - a for a, b in gaps):.0f} s)",
                              vmax=unit_vmax, nodes=nodes)

        # rate map before / after the 2nd free-roaming trial (spatial remapping)
        if len(specials) >= 2:
            _tt2, g2, _sn2, s0, s1 = specials[1]
            _spatial_page(pdf, *args, f"Unit {cid} — before freeroaming 2 (goal {g2})",
                          t0=float(t.min()), t1=s0, vmax=unit_vmax,
                          goal_xy=nodes.get(g2), nodes=nodes)
            _spatial_page(pdf, *args, f"Unit {cid} — after freeroaming 2 (goal {g2})",
                          t0=s1, t1=float(t.max()), vmax=unit_vmax,
                          goal_xy=nodes.get(g2), nodes=nodes)

        # ---- speed–firing-rate correlation page (whole length + 3 free-roaming
        #      trials + before/after the 2nd free-roaming trial) ----
        speed_windows = [("whole length", None, None)]
        for i, (tt, gn, sn, s0, s1) in enumerate(specials):
            speed_windows.append((f"freeroaming {i+1} (type {tt})", s0, s1))
        if len(specials) >= 2:
            _tt2, g2, _sn2, s0, s1 = specials[1]
            speed_windows.append(("before freeroaming 2", float(t.min()), s0))
            speed_windows.append(("after freeroaming 2", s1, float(t.max())))
        color = "tab:blue" if row.get("cell_type") == "pyramidal" else "tab:cyan"
        _speed_page(pdf, x, y, t, spike_times, dt, speed_windows, cid, color)

        # ---- event PETH/raster + theta phase coupling + phase precession pages,
        #      split goal-running / free-roaming / all (theta_events.py) ----
        if te_bundle is not None:
            try:
                import theta_events as TE
                TE.unit_pages(pdf, cid, spike_times, te_bundle)
            except Exception as e:
                print(f"  [theta-events] unit {cid} pages failed ({e}).")


def _spatial_page(pdf, x, y, t, spike_times, extent, bins, dt, sigma, speed,
                  title, t0=None, t1=None, vmax=None, goal_xy=None, start_xy=None,
                  nodes=None, jitter_m=SPIKE_JITTER_M):
    """One portrait PDF page: spike-on-path on top, rate map below. `nodes` draws
    the faint hexmaze behind both; `goal_xy`/`start_xy` mark the trial's goal (gold
    star) and start node (green ring) on both panels.

    The rate map is computed first so the spike panel can use it to scale each
    spike's jitter (see plot_spike_path)."""
    fig, (axp, axr) = plt.subplots(2, 1, figsize=(8.27, 11.69))   # A4 portrait
    rate, ext = make_rate_map(x, y, t, spike_times, extent, bins, dt, sigma,
                              t0=t0, t1=t1, speed_thresh=speed)
    plot_spike_path(axp, x, y, t, spike_times, "spikes on path", extent,
                    t0=t0, t1=t1, goal_xy=goal_xy, start_xy=start_xy, nodes=nodes,
                    rate=rate, jitter_m=jitter_m)
    if axp.get_legend_handles_labels()[1]:
        axp.legend(fontsize=6, loc="upper right", framealpha=0.6)
    im = _draw_map(axr, rate, ext, "rate map", vmax=vmax, nodes=nodes)
    _mark_goal_start(axr, goal_xy, start_xy)
    if im is not None:
        lbl = f"Hz (scale 0–{vmax:.1f})" if vmax else "Hz"
        fig.colorbar(im, ax=axr, fraction=0.046, label=lbl)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    pdf.savefig(fig); plt.close(fig)


def _parse_bins(s):
    try:
        a, b = s.lower().split("x")
        return int(a), int(b)
    except Exception:
        return 40, 25


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize curated Units in the session NWB (summary + per-unit PDFs).")
    parser.add_argument("--output_folder", required=True,
                        help="op folder with the NWB, *_sorting_output/phy_export and RecordingMeta.xlsx.")
    parser.add_argument("--config", required=False, default=None,
                        help="hm_tracker_paths.txt: the rat's BAD_CHANNELS are "
                             "never picked as the theta channel.")
    parser.add_argument("--bin_cm", type=float, default=5.0,
                        help="Spatial bin size in cm (square) in the plot_trials metre frame.")
    parser.add_argument("--smooth", type=float, default=2.0,
                        help="Gaussian smoothing sigma in bins (0 = none).")
    parser.add_argument("--speed", type=float, default=0.05,
                        help="Speed gate in m/s: only samples/spikes above this count toward "
                             "occupancy/rate maps (0 = no gating).")
    parser.add_argument("--units", type=int, nargs="+", default=None,
                        help="only write PDFs for these phy cluster ids (default: all good).")
    parser.add_argument("--no_theta_events", action="store_true",
                        help="skip the event-PETH / theta-phase / precession pages.")
    args = parser.parse_args()

    try:
        visualize(args.output_folder, bin_cm=args.bin_cm, sigma=args.smooth, speed=args.speed,
                  theta_events=not args.no_theta_events,
                  units_sel=set(args.units) if args.units else None,
                  config=args.config)
    except Exception as e:
        print(f"[viz] Failed: {e}")
        traceback.print_exc()
        sys.exit(1)
