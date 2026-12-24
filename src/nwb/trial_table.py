"""One row per trial for the session NWB: processing/Behavior/Trials.

"Trials_Data" has one row per step from node to node, so a trial in which the rat hardly moved has no
row there. This table has every planned trial of RecordingMeta.xlsx. All times are seconds on the
Position / spike clock, read off the Trial_Num blocks of the coordinate file like Trial_start_s there.

    nwb.processing["Behavior"]["Trials"].to_dataframe()

create_nwb.py writes it with the other behaviour. To add it to an NWB that is there already (nothing
else in the file is changed; a table that is there is replaced only with --again):
    python trial_table.py <session folder> [--again]
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import session_geometry  # noqa: E402

NAME = "Trials"
GOAL_PX = 25 + 5         # the tracker ends a trial within 25 px; the frame before may be a little farther
LAST_PX = 45             # "normal reached goal" is believed when the rat came this near (nodes are 54 px apart)
COLUMNS = {
    "trial": "trial number, as in Trial_Num and Trials_Data",
    "trial_type": "Trial_Type of RecordingMeta.xlsx",
    "start_node": "start node of the trial in RecordingMeta.xlsx (after a correction: the node that was used)",
    "goal_node": "goal node of the trial",
    "put_down_node": "node nearest to the rat when the trial starts ('' = not known)",
    "duration_s": "stop_time - start_time",
    "reached_goal": "yes / no: was the rat at the goal during the trial ('' = not known)",
    "first_at_goal_s": "first time at the goal, seconds on the Position clock (NaN = never, or not known)",
    "end_reason": "why the tracker ended the trial",
    "n_steps": "steps from node to node, the number of nodes in path minus one",
    "path": "nodes in the order the rat passed them, comma separated",
}


def _files(op, pattern):
    """Matching files, without the "._" files a Mac leaves on a share."""
    return [p for p in sorted(Path(op).glob(pattern)) if not p.name.startswith("._")]


def _tracker_summary(op):
    """{trial: (reason, rat_reached_goal)} from the tracker's .txt."""
    out, k = {}, None
    for f in _files(op, "*_Rat*.txt"):
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"Summary Trial (\d+)", line)
            if m:
                k = int(m.group(1))
            elif k is not None and line.startswith("[DEBUG] reason="):
                r = re.search(r'reason="([^"]*)".*rat_reached_goal=(\w+)', line)
                if r:
                    out[k] = (r.group(1), "yes" if r.group(2) == "True" else "no")
    return out


def _node(v):
    return "" if pd.isna(v) else str(int(v))


def trial_rows(op, df, windows):
    """One row per planned trial, or None without RecordingMeta.xlsx or trials in it. `df`: the
    coordinates of the session, `windows`: {trial: (start_s, end_s)} on the clock of its times."""
    meta = Path(op) / "RecordingMeta.xlsx"
    if not meta.exists():
        return None
    m = pd.read_excel(meta)
    if not {"Start_Nodes", "Goal_Node"} <= set(m.columns):
        return None
    m = m[m["Start_Nodes"].notna()].reset_index(drop=True)
    if not len(m):
        return None
    why = _tracker_summary(op)
    nodes = {str(int(k)): np.array((x, y), float) for k, x, y in session_geometry.node_table(op).itertuples(index=False)}
    tcol = next((c for c in ("Time (seconds)", "Timestamp") if c in df.columns), None)
    seconds = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float) if tcol else np.full(len(df), np.nan)
    trial = pd.to_numeric(df["Trial_Num"], errors="coerce").to_numpy(float) if "Trial_Num" in df.columns else np.full(len(df), np.nan)
    rat = df[["Rat_X", "Rat_Y"]].to_numpy(float)
    rows = []
    for i, r in m.iterrows():
        n = i + 1
        a, b = windows.get(n, (np.nan, np.nan))
        goal, path = _node(r["Goal_Node"]), r.get("paths")
        path = "" if path is None or pd.isna(path) else str(path).strip().strip(",")
        reason, reached = why.get(n, ("not recorded", ""))
        put, at_goal = "", np.nan
        q = np.flatnonzero((trial == n) & np.isfinite(rat).all(1))
        if len(q):
            put = min(nodes, key=lambda k: np.hypot(*(rat[q[0]] - nodes[k])))
            if goal in nodes:
                far = np.hypot(*(rat[q] - nodes[goal]).T)
                hit = q[far <= GOAL_PX]
                # the frame that ends a trial at the goal is not part of the trial any more
                end = reason == "normal reached goal" and far.min() <= LAST_PX
                reached = "yes" if len(hit) or end else "no"
                at_goal = seconds[hit[0]] if len(hit) else b if end else np.nan
        rows.append(dict(start_time=a, stop_time=b, trial=n, trial_type=int(r["Trial_Type"]) if pd.notna(r.get("Trial_Type")) else -1,
                         start_node=_node(r["Start_Nodes"]), goal_node=goal, put_down_node=put, duration_s=round(b - a, 3), reached_goal=reached,
                         first_at_goal_s=at_goal, end_reason=reason, n_steps=max(path.count(","), 0), path=path))
    return pd.DataFrame(rows)


def to_nwb(rows):
    """The table as a pynwb TimeIntervals."""
    from pynwb.epoch import TimeIntervals
    t = TimeIntervals(name=NAME, description="One row per planned trial, also those in which the rat hardly moved. "
                                             "start_time / stop_time: seconds on the Position / spike clock (NaN = trial not recorded).")
    for c, text in COLUMNS.items():
        t.add_column(name=c, description=text)
    for r in rows.to_dict("records"):
        t.add_interval(**r)
    return t


def add(op, again=False):
    """Adds the table to the session NWB in `op`. Returns its rows."""
    import h5py
    from pynwb import NWBHDF5IO
    import create_nwb
    import sleep_nwb_writer
    op = Path(op)
    nwb = sleep_nwb_writer.find_session_nwb(op)
    if nwb is None:
        raise SystemExit(f"{op}: no session NWB")
    df = pd.read_csv(_files(op, "*_Coordinates_Full_with_frames.csv")[0])
    sec = next(iter(_files(op, "*framewise_seconds.csv")), None)
    if sec is not None:
        df = create_nwb.pdf.merge_on_frame(df, pd.read_csv(sec), "Time (seconds)")
    rows = trial_rows(op, df, create_nwb.trial_windows_on_position_clock(df))
    if rows is None:
        raise SystemExit(f"{op}: no trials in RecordingMeta.xlsx")
    with h5py.File(nwb, "r") as f:
        there = f"processing/Behavior/{NAME}" in f
        if "processing/Behavior" not in f:
            raise SystemExit(f"{nwb}: no Behavior in it")
    if there and not again:
        raise SystemExit(f"{nwb}: has the table already (--again replaces it)")
    if there:
        create_nwb.drop_behavior_outputs(nwb, "Behavior", [NAME])
    with NWBHDF5IO(str(nwb), "r+") as io:
        f = io.read()
        f.processing["Behavior"].add(to_nwb(rows))
        io.write(f)
    return rows


if __name__ == "__main__":
    for folder in [a for a in sys.argv[1:] if not a.startswith("--")]:
        t = add(folder, "--again" in sys.argv)
        print(f"{folder}: {len(t)} trials, {(t.reached_goal == 'yes').sum()} reached the goal, {(t.n_steps == 0).sum()} without a step")
