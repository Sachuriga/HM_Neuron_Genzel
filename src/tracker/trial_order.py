"""The tracker's side of putdowns.py: keep the detections of a run, compare the
put-downs with the planned trials, write the report and, if wanted, a corrected plan.

Settings (hm_tracker_paths.txt):
  TRIAL_ORDER_CHECK  1 (default) = compare after every tracking and write
                     <op>/trial_order_check.txt; 0 = off
  TRIAL_ORDER_FIX    0 (default) = only report; 1 = when the match is clear, track the
                     session again with the corrected plan
"""
from __future__ import annotations

import os
from pathlib import Path

import putdowns

PER_TRIAL = ("Goal_Node", "Trial_Type", "Start_Nodes")      # one value per trial in the metafile


def _on(name, default):
    v = os.environ.get(name, "").strip().lower()
    return default if not v else v not in ("0", "false", "no", "off")


class DetectionLog:
    """What the network saw, one entry per video frame."""

    def __init__(self):
        self.time, self.looked, self._boxes, self.rat, self.researchers = [], [], [], [], []

    def __len__(self):
        return len(self.time)

    def add(self, seconds, looked, boxes, rat, researchers):
        self.time.append(seconds)
        self.looked.append(bool(looked))
        self._boxes.append(list(boxes))
        self.rat.append(rat)
        self.researchers.append(list(researchers))

    def boxes(self, i):
        return self._boxes[i] if i < len(self._boxes) else []

    def frames(self):
        return list(zip(range(len(self)), self.time, self.rat, self.researchers, self.looked))


def starts(t):
    """TRACK_MODE = cameras: the whole session is known before the first trial begins. Returns the
    moments (ms in the video) at which the rat is put down, one per trial, so that no trial starts
    earlier - for example when the rat, still in the maze after a trial, walks past the next start
    node by itself. None (each trial starts as before) when the put-downs do not clearly belong to
    the trials one by one: another number, another order, "unsure", or a session with fixed times."""
    try:
        if not _on("TRIAL_ORDER_CHECK", True) or t.start_point is not None or t.special_start_seconds \
                or t.special_end_seconds or t.special_trials or t.unnormal_intervals:
            return None
        c, fps = t.cameras, t.vid_fps or 30
        if getattr(c, "putdowns", None) is None:
            frames = []
            for i in range(len(c.f.time)):
                rat, people, _, _ = c.look(i)
                frames.append((i, i / fps, rat, people, True))
            c.putdowns = putdowns.find_putdowns(frames, t.nodes_dict, fps)
        n = int(t.num_trials)
        goals = [t.nodes_dict.get(str(g)) for g in t.goal_nodes[:n]]
        plan = [t.nodes_dict[str(s)] for s in t.start_nodes[:n]], goals + [None] * (n - len(goals))
        put, _ = putdowns.without_surplus(c.putdowns, *plan)
        put, _ = putdowns.not_in_hand(put, plan[0])
        if len(put) != n:
            return None
        m = putdowns.match_session(put, *plan)
        return [1000. * p.time for p in put] if m.kind in ("as planned", "wrong node") else None
    except Exception as e:
        print(f"[TRIAL ORDER] put-downs could not be found before the trials: {type(e).__name__}: {e}")
        return None


def check(tracker):
    """Compare, print and write the report. Returns the path of the corrected plan when
    the session should be tracked again with it, else None. Never raises: the tracking
    itself is finished and saved at this point."""
    try:
        return _check(tracker)
    except Exception as e:
        print(f"[TRIAL ORDER] check failed, tracking is not affected: {type(e).__name__}: {e}")
        return None


def _check(t):
    again = bool(t.metadata.get("trial_order_corrected"))
    if not again:                      # a corrected plan of an earlier tracking no longer counts
        old = Path(t.out_path) / "trial_order" / os.path.basename(t.xlsx_src_path or "RecordingMeta.xlsx")
        if old.is_file():
            old.unlink()
            if not any(old.parent.iterdir()):
                old.parent.rmdir()
    if not _on("TRIAL_ORDER_CHECK", True) or not len(t.detections):
        return None
    n = int(t.num_trials)
    starts, goals = [str(x) for x in t.start_nodes[:n]], [str(x) for x in t.goal_nodes[:n]]
    pd_ = putdowns.find_putdowns(t.detections.frames(), t.nodes_dict, t.vid_fps or 30)
    goal_xy = [t.nodes_dict.get(g) for g in goals] + [None] * (len(starts) - len(goals))
    pd_, surplus = putdowns.without_surplus(pd_, [t.nodes_dict[s] for s in starts], goal_xy)
    pd_, held = putdowns.not_in_hand(pd_, [t.nodes_dict[s] for s in starts])
    m = putdowns.match_session(pd_, [t.nodes_dict[s] for s in starts], goal_xy)
    m.notes += [f"rat still in the hand at {int(p.time // 60)}:{p.time % 60:04.1f} near {p.node}, put down later on the planned node" for p in held]
    m.notes += [f"left out: put-down at {int(p.time // 60)}:{p.time % 60:04.1f} near {p.node}, the others fit every trial" for p in surplus]
    tracked = len(t.trial_times)
    lines = ["TRIAL ORDER CHECK" + (" (after tracking with the corrected plan)" if again else "")]
    lines += putdowns.report(m, pd_, starts, goals, t.nodes_dict)
    if tracked < n:
        lines.append(f"  The tracker finished {tracked} of {n} trials.")
    fix = None
    if m.kind in ("order", "wrong node") and not again:
        special = t.special_start_seconds or t.special_end_seconds or t.special_trials or t.unnormal_intervals
        if special:
            lines.append("  Not corrected: Special_Trials / Unnormal_Intervals name trials by number; "
                         "correct the metafile by hand.")
        elif not _on("TRIAL_ORDER_FIX", False):
            lines.append("  Not corrected (TRIAL_ORDER_FIX=0). Set it to 1 to track again in this order, "
                         "or correct the metafile in the ip folder.")
        else:
            fix = write_corrected(t, m, pd_, starts)
            lines.append("  Corrected: tracked again with this plan. RecordingMeta.xlsx in the OP folder has the "
                         "trials as they were run (columns planned_row, planned_start_node); the one in the ip "
                         "folder is unchanged. Please check.")
    text = "\n".join(lines)
    print("\n" + text + "\n")
    for line in lines:
        t.logger.info(line)
    out = Path(t.out_path) / "trial_order_check.txt"
    out.write_text((out.read_text(encoding="utf-8") + "\n\n" if again and out.exists() else "") + text + "\n",
                   encoding="utf-8")
    return fix


def write_corrected(t, match, pd_, starts):
    """RecordingMeta.xlsx with the trials as they were run, in <op>/trial_order/."""
    import openpyxl
    wb = openpyxl.load_workbook(t.xlsx_src_path)
    ws = wb.active
    head = [c.value for c in ws[1]]
    rows = {c: [ws.cell(row=r + 2, column=head.index(c) + 1).value for r in range(len(starts))]
            for c in PER_TRIAL if c in head}
    extra = [c for c in head if str(c).lower() == "did_not_reach"]
    for c in extra:
        rows[c] = [ws.cell(row=r + 2, column=head.index(c) + 1).value for r in range(len(starts))]
    first = len(head) + 1
    for k, name in enumerate(("planned_row", "planned_start_node", "start_node_used_because")):
        ws.cell(row=1, column=first + k, value=name)
    for i, p in enumerate(pd_):
        j = match.rows[i]
        for c, v in rows.items():
            ws.cell(row=i + 2, column=head.index(c) + 1, value=v[j])
        far = putdowns._dist(p.pos, t.nodes_dict[starts[j]]) > putdowns.NODE_PX
        if far:
            ws.cell(row=i + 2, column=head.index("Start_Nodes") + 1, value=int(p.node))
        why = "rat was put on this node" if far else ("run in this place" if i != j else "as planned")
        for k, v in enumerate((j + 1, int(starts[j]), why)):
            ws.cell(row=i + 2, column=first + k, value=v)
    out = Path(t.out_path) / "trial_order"
    out.mkdir(exist_ok=True)
    path = out / os.path.basename(t.xlsx_src_path)
    wb.save(path)
    return str(path)
