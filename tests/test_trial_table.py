"""One row per trial in the session NWB (src/nwb/trial_table.py)."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(REPO / "src"), str(REPO / "src" / "nwb")]
pytest.importorskip("pynwb")
import trial_table as TT  # noqa: E402

FPS = 30.
NODES = {"101": (100, 100), "102": (150, 100), "103": (200, 100)}


def session(op, cameras=True):
    """Trial 1 walks 101 -> 103 (the goal), trial 2 stays on 102, trial 3 was never recorded."""
    op.mkdir()
    n = 300
    x, y, t = np.full(n, 100.), np.full(n, 100.), np.full(n, np.nan)
    t[30:120], x[30:120] = 1, np.linspace(100, 200, 90)
    t[150:240], x[150:240] = 2, 150.
    df = pd.DataFrame({"Frame_Index": np.arange(n), "Timestamp": np.arange(n) / FPS - 2, "Trial_Num": t, "Rat_X": x, "Rat_Y": y})
    df.to_csv(op / "20260306_Rat1_Coordinates_Full_with_frames.csv", index=False)
    pd.DataFrame({"Start_Nodes": [101, 102, 101], "Goal_Node": [103] * 3, "Trial_Type": [1, 1, 5],
                  "paths": ["101,102,103", "102", np.nan]}).to_excel(op / "RecordingMeta.xlsx", index=False)
    (op / "20260306_Rat1.txt").write_text(
        'Summary Trial 1\n[DEBUG] reason="normal reached goal" | goal_node=103 | rat_reached_goal=True | x\n'
        'Summary Trial 2\n[DEBUG] reason="researcher near rat 150px" | goal_node=103 | rat_reached_goal=False | x\n')
    (op / "._20260306_Rat1_Coordinates_Full_with_frames.csv").write_bytes(b"\x00\x05\x16\x07\xb0")     # a Mac was here
    if cameras:
        (op / "20260306_Rat1_tracking_geometry.json").write_text(json.dumps(dict(nodes_px=NODES, px_per_m=147.)))
    return df


@pytest.mark.parametrize("cameras", [True, False])
def test_every_planned_trial_has_a_row(tmp_path, cameras, monkeypatch):
    import create_nwb
    (tmp_path / "nodes.csv").write_text("".join(f"{n},{x},{y}\n" for n, (x, y) in NODES.items()))
    monkeypatch.setattr(TT.session_geometry, "NODE_LIST", tmp_path / "nodes.csv")      # used in the stitched picture
    df = session(tmp_path / "op", cameras)
    r = TT.trial_rows(tmp_path / "op", df, create_nwb.trial_windows_on_position_clock(df))
    assert r.trial.tolist() == [1, 2, 3] and r.trial_type.tolist() == [1, 1, 5] and r.n_steps.tolist() == [2, 0, 0]
    assert r.start_time[0] == pytest.approx(-1) and r.stop_time[1] == pytest.approx(239 / FPS - 2) and np.isnan(r.start_time[2])
    assert r.reached_goal.tolist() == ["yes", "no", ""] and r.end_reason[2] == "not recorded"
    assert r.put_down_node.tolist() == ["101", "102", ""]
    assert r.first_at_goal_s[0] == pytest.approx(r.stop_time[0], abs=.95) and np.isnan(r.first_at_goal_s[1])


def test_added_to_a_finished_nwb_and_nothing_else_changes(tmp_path):
    from pynwb import NWBHDF5IO, NWBFile, TimeSeries
    op = tmp_path / "op"
    session(op)
    f = NWBFile("s", "i", datetime(2026, 3, 6, tzinfo=timezone.utc))
    f.create_processing_module("Behavior", "b").add(TimeSeries("Position", np.arange(9.), "px", rate=1.))
    f.add_unit(spike_times=[1., 2.])
    nwb = op / "Rat1_20260306_maze_merged.nwb"
    with NWBHDF5IO(str(nwb), "w") as io:
        io.write(f)
    assert len(TT.add(op)) == 3
    with pytest.raises(SystemExit):
        TT.add(op)                                # not a second time without asking
    TT.add(op, again=True)
    with NWBHDF5IO(str(nwb), "r") as io:
        g = io.read()
        t = g.processing["Behavior"]["Trials"].to_dataframe()
        assert t.trial.tolist() == [1, 2, 3] and t.path.tolist() == ["101,102,103", "102", ""]
        assert g.units["spike_times"][0].tolist() == [1., 2.] and g.processing["Behavior"]["Position"].data[:].tolist() == list(range(9))


@pytest.mark.parametrize("last, reason, reached", [(34, "normal reached goal", "yes"), (34, "researcher near rat 150px", "no"), (80, "normal reached goal", "no")])
def test_the_frame_that_ended_the_trial_at_the_goal_counts(tmp_path, last, reason, reached):
    op = tmp_path / "op"
    df = session(op)
    df.loc[df.Trial_Num == 1, "Rat_X"] = np.linspace(100, 200 - last, 90)
    (op / "20260306_Rat1.txt").write_text(f'Summary Trial 1\n[DEBUG] reason="{reason}" | rat_reached_goal=True | x\n')
    r = TT.trial_rows(op, df, {1: (-1., 1.97)})
    assert r.reached_goal[0] == reached and (r.first_at_goal_s[0] == 1.97 if reached == "yes" else np.isnan(r.first_at_goal_s[0]))
