"""The trial rules on made-up sessions with every trial type.

Each session is a script of the rat and the researchers, frame by frame. It goes through the
tracker twice: as boxes of the stitched picture (TRACK_MODE = stitched) and as merged positions
of the 12 cameras (TRACK_MODE = cameras). Both must give the same trials, and the ones the
script means. No video, no network, no window; Excel is never touched."""
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "tracker", ROOT / "src"):
    sys.path.insert(0, str(p))

import camera_fusion as CF
import camera_mode as CM
import TrackerYolov11 as T
import trial_order
from maze_geometry import MazeGeometry

FPS = 5                                    # the rules count seconds, so a slow video is enough
NODE_LIST = ROOT / "src" / "tools" / "node_list_new.csv"
STITCHED = {k: tuple(v) for k, v in T.mask.create_node_dict(str(NODE_LIST)).items()}
RAT, PERSON = (24, 16), (90, 90)           # sizes of the boxes
AWAY = None                                # a researcher that no camera sees


class StitchedNodes(MazeGeometry):
    """The camera way with the node positions of the stitched picture, to compare the two ways."""

    def node_pixels(self):
        return {n: STITCHED[n] for n in super().node_pixels() if n in STITCHED}


GEO = StitchedNodes()
NEXT = {}
for a_, b_ in GEO.edges:
    NEXT.setdefault(a_, []).append(b_)
    NEXT.setdefault(b_, []).append(a_)


def way(a, b, avoid=()):
    """Shortest way between two nodes along the corridors."""
    todo, came = [a], {a: None}
    for n in todo:
        for m in NEXT[n]:
            if m not in came and (m not in avoid or m == b):
                came[m] = n
                todo.append(m)
    out = [b]
    while came[out[-1]] is not None:
        out.append(came[out[-1]])
    return out[::-1]


class World:
    """What happens, one entry per frame: the rat (or None) and the researchers."""

    def __init__(self, extra=()):
        self.rat, self.people, self.extra = [], [], [tuple(e) for e in extra]

    @property
    def t(self):
        return len(self.rat) / FPS

    def _add(self, rat, *people):
        self.rat.append(None if rat is None else (float(rat[0]), float(rat[1])))
        self.people.append([tuple(map(float, p)) for p in people if p is not None] + self.extra)

    def stay(self, seconds, at=None, person=AWAY):
        for _ in range(round(seconds * FPS)):
            self._add(at and xy(at), person and xy(person))
        return self

    def walk(self, nodes, each=2., person=AWAY):
        for a, b in zip(nodes[:-1], nodes[1:]):
            for k in range(round(each * FPS)):
                self._add(np.array(xy(a)) + (np.array(xy(b)) - xy(a)) * k / round(each * FPS), person and xy(person))
        self._add(xy(nodes[-1]), person and xy(person))
        return self

    def run_for(self, seconds, nodes, each=2.):
        """Back and forth along `nodes`."""
        end = self.t + seconds
        while self.t < end:
            self.walk(nodes, each)
            nodes = nodes[::-1]
        for a in (self.rat, self.people):
            del a[round(end * FPS):]
        return self

    def carry(self, a, b, seconds=15.):
        """A researcher comes to the rat, takes it to another node and puts it there."""
        a, b = np.array(xy(a)), np.array(xy(b))
        for k in range(round(3 * FPS)):                                   # comes near from outside
            self._add(a, a + [0, 300 * (1 - k / (3 * FPS)) + 20])
        n = round(seconds * FPS)
        for k in range(n):
            p = a + (b - a) * k / n
            self._add(p, p + [0, 10])
        return self

    def put(self, node, leave=3.):
        """The rat is free on `node`, the researcher walks away. Returns the moment."""
        t = self.t
        b = np.array(xy(node))
        for k in range(round(leave * FPS)):
            self._add(b, b + [0, 62 + 400 * k / (leave * FPS)])
        return t

    # ---- the two ways to look at it
    def boxes(self, i):
        out = []
        if self.rat[i] is not None:
            (x, y), (w, h) = self.rat[i], RAT
            out.append((round(x) - w // 2, round(y) - h // 2, round(x) + w // 2, round(y) + h // 2, "rat", .9, 0))
        for x, y in self.people[i]:
            w, h = PERSON
            out.append((round(x) - w // 2, round(y) - h // 2, round(x) + w // 2, round(y) + h // 2, "researcher", .9, 1))
        return out

    def held(self, i):
        b = self.boxes(i)
        if not b or b[0][4] != "rat":
            return False
        x1, y1, x2, y2 = b[0][:4]
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        return any((c[0] <= cx <= c[2] and c[1] <= cy <= c[3]) or T.Tracker._box_overlap_ratio(b[0][:4], c[:4]) > .1 for c in b[1:])

    def log(self, start=0):
        d = trial_order.DetectionLog()
        for i in range(start, len(self.rat)):
            d.add(i / FPS, True, self.boxes(i), None, [])
        return d

    def source(self):
        n = len(self.rat)
        px = np.array([(np.nan, np.nan) if r is None else (round(r[0]), round(r[1])) for r in self.rat], float)
        neck = GEO.from_picture(px)
        seen = np.isfinite(px).all(1)
        xy_ = np.repeat(neck[:, None], 13, 1)
        f = CF.Fused(["snout", "leftear", "rightear", "midbrain", "neck", "leftshoulder", "rightshoulder", "upperback", "midbody",
                      "lefthip", "righthip", "lowerback", "tailbase"], np.arange(n) / FPS + 3.7, xy_, np.ones((n, 13)), neck,
                     np.where(seen, CF.SEEN, CF.NONE), neck + [-6, 0], np.zeros(n), np.zeros(n, int), np.full(n, .9), np.ones(n, int),
                     np.ones(n, int), np.full(n, np.nan), np.array([self.held(i) for i in range(n)]), seen,
                     head_err=np.full(n, 5.), neck_height=np.full(n, np.nan), best_view=np.full(n, -1),
                     researchers=[[b[:4] for b in self.boxes(i) if b[4] == "researcher"] for i in range(n)])
        return CM.CameraSource(f, GEO, type("Clock", (), {"qc": {}})(), "made up")


def xy(p):
    return STITCHED[p] if isinstance(p, str) else p


def near(a, b, px):
    return np.hypot(a[0] - b[0], a[1] - b[1]) <= px


def first(w, node, px, after):
    """Moment the rat is within `px` of the node (the rules count whole pixels)."""
    return next(i for i in range(round(after * FPS), len(w.rat)) if w.rat[i] is not None and near(np.round(w.rat[i]), xy(node), px)) / FPS


# --------------------------------------------------------------------- the tracker without a video
class NoVideoFile:
    frames = 0

    def __init__(self, *a):
        self.i = 0

    def read(self):
        if self.i >= self.frames:
            return False, None
        self.i += 1
        return True, np.zeros((8, 8, 3), np.uint8)

    def get(self, what):
        return {T.cv2.CAP_PROP_FPS: FPS, T.cv2.CAP_PROP_FRAME_COUNT: self.frames, T.cv2.CAP_PROP_POS_FRAMES: self.i,
                T.cv2.CAP_PROP_POS_MSEC: (self.i - 1) * 1000 / FPS}.get(what, 0)

    def set(self, what, value):
        if what == T.cv2.CAP_PROP_POS_FRAMES:
            self.i = int(value)

    def release(self):
        pass


class NoWriter:
    def __init__(self, *a):
        pass

    def write(self, f):
        pass

    def release(self):
        pass


@pytest.fixture(autouse=True)
def quiet(monkeypatch):
    for name in ("imshow", "namedWindow", "resizeWindow", "destroyAllWindows"):
        monkeypatch.setattr(T.cv2, name, lambda *a, **k: None)
    for name in ("putText", "circle", "line", "polylines", "rectangle", "arrowedLine"):      # the picture is not looked at
        monkeypatch.setattr(T.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(T.cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(T.cv2, "VideoCapture", NoVideoFile)
    monkeypatch.setattr(T.cv2, "resize", lambda f, *a, **k: f)
    monkeypatch.setattr(T, "ThreadedVideoWriter", NoWriter)
    monkeypatch.setattr(T.Tracker, "compute_motion", lambda self, f: True)
    monkeypatch.setattr(T.Tracker, "_close_excel_if_open", lambda self, p: None)
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "0")


def metafile(folder, starts, goals, types, **more):
    """RecordingMeta.xlsx as the researchers fill it in."""
    n = len(starts)
    cols = dict(Rat_ID=[1], Date=[20260306], Repeat=[1], Day=[1], Session=[1], Num_Trials=[n], Start_Min=[0], Start_Sec=[0], Stop_Min=[0],
                Stop_Sec=[0], Start_At_Trial_Num=[1], Start_Nodes=[int(s) for s in starts], Goal_Node=[int(s) for s in goals], Trial_Type=types)
    cols.update(more)
    wb = openpyxl.Workbook()
    for c, (name, values) in enumerate(cols.items(), 1):
        for r, v in enumerate([name, *values], 1):
            wb.active.cell(row=r, column=c, value=v)
    Path(folder).mkdir(parents=True, exist_ok=True)
    wb.save(Path(folder) / "RecordingMeta.xlsx")
    return str(Path(folder) / "RecordingMeta.xlsx")


def track(w, xlsx, out, mode, **meta):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(w.rat)
    pd.DataFrame({"Frame": np.arange(n), "Seconds From Creation": np.arange(n) / FPS + 3.7}).to_csv(out / "stitched_framewise_seconds.csv", index=False)
    NoVideoFile.frames = n
    m = T.parse_metadata_xlsx(xlsx)
    m.update(xlsx_src_path=xlsx, input_folder=str(out), **meta)
    start = int(float(m["start_point"]) * FPS) if m["start_point"] is not None else 0
    how = dict(detections=w.log(start)) if mode == "stitched" else dict(cameras=w.source())
    return T.Tracker(vp="made up", nl=str(NODE_LIST), out=str(out), metadata=m, onnx_weight=None, **how)


def summary(t, out):
    """Everything the trial rules decide."""
    lines = [l for l in (Path(out) / "20260306_Rat1.txt").read_text().splitlines()]
    path = [l for l in lines if l[:1].isdigit()]
    why = [l for l in lines if l.startswith(("[DEBUG]", "Trial End", "Summary"))]
    steps = [l.split(") ")[0] + ")" + l.split(") ")[1] for l in lines if l.startswith("(")]          # nodes and times, without the lengths
    c = pd.read_csv(Path(out) / "20260306_Rat1_Coordinates_Full.csv")
    table = c[["Frame_Index", "Timestamp", "Trial_Num", "Rat_X", "Rat_Y", "Researcher_X", "Researcher_Y"]].round(0)
    return dict(times=t.trial_times, delays=t.trial_delays, path=path, why=why, steps=steps, table=table)


def both_ways(w, tmp_path, starts, goals, types, **more):
    x = metafile(tmp_path / "ip", starts, goals, types, **more)
    a, b = (summary(track(w, x, tmp_path / m, m), tmp_path / m) for m in ("stitched", "cameras"))
    for k in ("times", "delays", "path", "why", "steps"):
        assert a[k] == b[k], k
    pd.testing.assert_frame_equal(a["table"], b["table"])
    return b


def trials(r):
    """[(start s, end s, reason)] in video seconds."""
    why = [l.split('"')[1] for l in r["why"] if l.startswith("[DEBUG]")]
    return [(round(float(s) - 3.7, 2), round(float(e) - 3.7, 2), y) for (_, s, e), y in zip(r["times"], why)]


# --------------------------------------------------------------------- the sessions
GOAL = "314"


def test_normal_trials(tmp_path):
    w, want = World(extra=[(20, 690)]), []
    w.stay(20)
    at = "205"
    for s in ("205", "417", "110"):
        w.carry(at, s) if w.t > 20 else w.stay(5, s, person=s)
        t0 = w.put(s)
        w.walk(way(s, GOAL))
        want.append((t0, first(w, GOAL, 25, t0), "normal reached goal"))
        w.stay(5, GOAL)
        at = GOAL
    r = both_ways(w, tmp_path, ("205", "417", "110"), [GOAL] * 3, [1, 1, 1])
    assert trials(r) == want
    assert [p.split(",")[-2] for p in r["path"]] == [GOAL] * 3


def test_new_goal_trial_first_then_normal(tmp_path):
    """Type 2: ends after 10 minutes, once the goal was reached."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).stay(20, GOAL).run_for(t0 + 640 - w.t, way(GOAL, "401"))
    w.carry(w.rat[-1], "110")
    t1 = w.put("110")
    w.walk(way("110", GOAL)).stay(4, GOAL)
    r = both_ways(w, tmp_path, ("205", "110"), [GOAL] * 2, [2, 1])
    (a, b, why), second = trials(r)
    assert a == t0 and 600 <= b - a <= 660 and why == "NGL 10min timeout"
    assert second == (t1, first(w, GOAL, 25, t1), "normal reached goal")


def test_probe_trial(tmp_path):
    """Type 3: for 2 minutes nothing ends it; then a researcher shows up, then the rat at the goal ends it."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).run_for(t0 + 125 - w.t, way(GOAL, "302"))
    t2 = w.t
    w.stay(3, w.rat[-1], person=(xy(GOAL)[0] - 330, xy(GOAL)[1] + 330))
    a = min(NEXT, key=lambda n: np.hypot(*np.subtract(xy(n), w.rat[-1])) if n in STITCHED else 1e9)
    w.walk(way(a, "302")).walk(way("302", GOAL)).stay(5, GOAL)
    r = both_ways(w, tmp_path, ("205",), [GOAL], [3])
    (s, e, why), = trials(r)
    assert s == t0 and why == "probe complete" and e >= t2 and e == first(w, GOAL, 25, t2)


@pytest.mark.parametrize("kind", [4, 5, 6])
def test_ten_minute_trials_and_the_lockout_after_them(tmp_path, kind):
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).stay(5, GOAL).run_for(t0 + 604 - w.t, way(GOAL, "401"))
    r1 = w.t
    w.carry(w.rat[-1], "110")
    t1 = w.put("110")
    w.walk(way("110", GOAL)).stay(5, GOAL)
    w.carry(GOAL, "417")
    t2 = w.put("417")
    w.walk(way("417", GOAL)).stay(5, GOAL)
    r = both_ways(w, tmp_path, ("205", "110", "417"), [GOAL] * 3, [kind, 1, kind])
    got = trials(r)
    assert got[0][0] == t0 and got[0][2] == "NGL 10min timeout" and 600 <= got[0][1] - t0 <= r1 - t0
    assert got[1] == (t1, first(w, GOAL, 25, t1), "normal reached goal")
    assert len(got) == 2 and r["table"].Trial_Num.max() == 3 and t2 < w.t             # the third one runs until the end of the video


def test_ten_minutes_end_also_when_the_rat_was_just_picked_up(tmp_path):
    """Rat6, 13 July 2026, trial 14: picked up 0.9 s before the ten minutes were over."""
    w = World().stay(5, "205", person="205")
    t1 = w.put("205")
    w.walk(way("205", GOAL)).stay(4, GOAL)
    w.run_for(t1 + 599 - w.t, way(GOAL, "205"))
    w.stay(20)                                               # in the hand of a researcher, nobody sees it
    t2 = w.put("417")
    w.walk(way("417", GOAL)).stay(4, GOAL)
    t = track(w, metafile(tmp_path / "ip", ["205", "417"], [GOAL] * 2, [4, 1]), tmp_path / "op", "cameras")
    a, b = trials(summary(t, tmp_path / "op"))
    assert a[2] == "NGL 10min timeout" and abs(a[1] - a[0] - 600) < 1
    assert b[2] == "normal reached goal" and abs(b[0] - t2) < .5


def test_a_trial_is_over_when_the_rat_is_put_down_for_the_next_one(tmp_path, monkeypatch):
    """Rat5, 20 July 2026, trial 14: taken out 34 s before the ten minutes were over and put down
    for trial 15 before they were full."""
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "1")
    w = World().stay(5, "205", person="205")
    t1 = w.put("205")
    w.walk(way("205", GOAL)).stay(4, GOAL)
    w.run_for(t1 + 560 - w.t, way(GOAL, "205"))
    w.stay(20)
    t2 = w.put("417")
    w.walk(way("417", GOAL)).stay(4, GOAL)
    t = track(w, metafile(tmp_path / "ip", ["205", "417"], [GOAL] * 2, [4, 1]), tmp_path / "op", "cameras")
    a, b = trials(summary(t, tmp_path / "op"))
    assert t2 < t1 + 600
    assert a[2] == "NGL, next put-down" and abs(a[1] - t2) < .5
    assert b[2] == "normal reached goal" and abs(b[0] - t2) < .5


def test_ten_minutes_without_the_goal_ends_when_the_rat_is_taken(tmp_path):
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.run_for(t0 + 660 - w.t, way("205", "417", avoid=(GOAL,)))
    t1 = w.t
    w.carry(w.rat[-1], "110").put("110")
    w.stay(5, "110")
    (s, e, why), = trials(both_ways(w, tmp_path, ("205", "110"), [GOAL] * 2, [5, 1], Did_Not_Reach=[1, 0]))
    assert s == t0 and why == "researcher near rat 150px" and t1 <= e <= t1 + 3


def test_did_not_reach_the_goal(tmp_path):
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.run_for(90, way("205", "110", avoid=(GOAL,)))
    t1 = w.t
    w.carry(w.rat[-1], "417")
    t2 = w.put("417")
    w.walk(way("417", GOAL)).stay(3, GOAL)
    a, b = trials(both_ways(w, tmp_path, ("205", "417"), [GOAL] * 2, [1, 1], did_not_reach=[1, 0]))
    assert a[0] == t0 and a[2] == "researcher near rat 150px" and t1 <= a[1] <= t1 + 3
    assert b == (t2, first(w, GOAL, 25, t2), "normal reached goal")


def test_trials_with_fixed_times(tmp_path):
    """Special_Trials 2@12:05: the first trial is ended at 12:05, neither its 10 minutes nor a
    researcher end it, and the second cannot begin earlier.
    Special_Trials_End 3@14:30: the third goes on until 14:30 although the rat is at the goal."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).run_for(725 - w.t - 4, way(GOAL, "302"))
    w.carry(w.rat[-1], "110", seconds=8)
    t1 = w.put("110")
    w.walk(way("110", GOAL)).stay(5, GOAL).carry(GOAL, "417")
    t2 = w.put("417")
    w.walk(way("417", GOAL)).run_for(880 - w.t, way(GOAL, "302"))
    r = both_ways(w, tmp_path, ("205", "110", "417"), [GOAL] * 3, [4, 1, 1], Special_Trials=["2@12:05"], Special_Trials_End=["3@14:30"])
    a, b, c = trials(r)
    assert a == (t0, 725., "forced by special trial schedule")
    assert b == (t1, first(w, GOAL, 25, t1), "normal reached goal")
    assert c == (t2, 870., "forced by end schedule")


def test_a_fixed_start_is_not_corrected_by_the_order_check(tmp_path, monkeypatch):
    """Special_Trials name trials by number: a mistake is reported, the plan stays."""
    real = [("205", GOAL, 1), ("404", GOAL, 1), ("110", GOAL, 1), ("223", GOAL, 1), ("102", GOAL, 1)]
    plan = [("205", GOAL, 1), ("417", GOAL, 1), *real[2:]]
    w = as_run(real)
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "1")
    monkeypatch.setenv("TRIAL_ORDER_FIX", "1")
    t = track(w, metafile(tmp_path / "ip", *zip(*plan), Special_Trials=["5@00:10"]), tmp_path / "op", "cameras")
    report = (tmp_path / "op" / "trial_order_check.txt").read_text()
    assert t.corrected_plan is None and "another node" in report and "name trials by number" in report


def test_unnormal_interval(tmp_path):
    """Unnormal_Intervals 1:0-4: nothing ends trial 1 before minute 4, then it is ended."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).run_for(250 - w.t, way(GOAL, "302"))
    w.carry(w.rat[-1], "110")
    t1 = w.put("110")
    w.walk(way("110", GOAL)).stay(3, GOAL)
    a, b = trials(both_ways(w, tmp_path, ("205", "110"), [GOAL] * 2, [1, 1], Unnormal_Intervals=["1:0-4"]))
    assert a == (t0, 240., "unnormal interval timeout")
    assert b == (t1, first(w, GOAL, 25, t1), "normal reached goal")


def test_researcher_waits_at_the_goal(tmp_path):
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.run_for(30, way("205", "210"))
    t1 = w.t
    w.stay(40, w.rat[-1], person=(xy(GOAL)[0], xy(GOAL)[1] - 40))
    w.carry(w.rat[-1], "110").put("110")
    w.stay(5, "110")
    (s, e, why), = trials(both_ways(w, tmp_path, ("205", "110"), [GOAL] * 2, [1, 1]))
    assert s == t0 and why.startswith("researcher at goal") and t1 + 4 <= e <= t1 + 31


def test_start_and_stop_time(tmp_path):
    w = World().stay(60).stay(30, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).stay(5, GOAL).carry(GOAL, "110")
    t1 = w.put("110")
    w.walk(way("110", "105"), each=4.)
    stop = w.t - 10
    w.stay(100, "105")
    r = both_ways(w, tmp_path, ("205", "110"), [GOAL] * 2, [1, 1], Start_Sec=[70], Stop_Min=[int(stop // 60)], Stop_Sec=[stop % 60])
    assert trials(r) == [(t0, first(w, GOAL, 25, t0), "normal reached goal")]
    seen = r["table"].dropna(subset=["Trial_Num"])
    assert seen[seen.Trial_Num == 2].Frame_Index.min() == round(t1 * FPS) and r["table"].dropna(subset=["Rat_X"]).Frame_Index.max() < stop * FPS + 1


def test_rat_not_seen_for_a_while(tmp_path):
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    p = way("205", GOAL)
    w.walk(p[:6]).stay(6).walk(p[5:]).stay(4, GOAL)
    r = both_ways(w, tmp_path, ("205",), [GOAL], [1])
    assert trials(r) == [(t0, first(w, GOAL, 25, t0), "normal reached goal")]


# --------------------------------------------------------------------- put on the wrong node
PLAN = [("205", GOAL, 6), ("417", GOAL, 1), ("110", GOAL, 1), ("223", GOAL, 4), ("102", GOAL, 1), ("408", GOAL, 1)]


def as_run(real):
    """A session in which the trials really go like `real`: [(start node, goal, type)]."""
    w, at = World(), None
    for s, goal, kind in real:
        w.carry(at, s) if at else w.stay(5, s, person=s)
        t0 = w.put(s)
        w.walk(way(s, goal)).stay(3, goal)
        if kind in (4, 5, 6):
            w.run_for(t0 + 604 - w.t, way(goal, "302"))
            w.walk([n for n in way("302", goal)]).stay(3, goal)
        at = w.rat[-1]
    w.carry(at, "121").stay(5)
    return w


def corrected(w, tmp_path, plan, monkeypatch):
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "1")
    monkeypatch.setenv("TRIAL_ORDER_FIX", "1")
    out = tmp_path / "cameras"
    x = metafile(tmp_path / "ip", *zip(*plan))
    before = Path(x).read_bytes()
    t = track(w, x, out, "cameras")
    report = (out / "trial_order_check.txt").read_text()
    if t.corrected_plan:
        t = track(w, t.corrected_plan, out, "cameras", trial_order_corrected=True)
    assert Path(x).read_bytes() == before                              # the researcher's file is never changed
    return t, summary(t, out), report


def truth(w, tmp_path, real):
    return summary(track(w, metafile(tmp_path / "right", *zip(*real)), tmp_path / "truth", "cameras"), tmp_path / "truth")


def same(a, b):
    for k in ("times", "delays", "path", "why", "steps"):
        assert a[k] == b[k], k
    pd.testing.assert_frame_equal(a["table"], b["table"])


@pytest.mark.parametrize("check, start_is_right", [("1", True), ("0", False)])
def test_a_trial_starts_when_the_rat_is_put_down_for_it(tmp_path, monkeypatch, check, start_is_right):
    """Rat1, 5 March 2026: a trial ends because the researcher comes near, the rat walks on past the
    next start node, and only then it is picked up and put down there."""
    monkeypatch.setenv("TRIAL_ORDER_CHECK", check)
    w = World().stay(5, "205", person="205")
    w.put("205")
    w.run_for(60, way("205", "110", avoid=(GOAL,)))
    a = min((n for n in NEXT if n in STITCHED), key=lambda n: np.hypot(*np.subtract(xy(n), w.rat[-1])))
    for k in way(a, "417")[1:]:                              # the researcher walks with the rat, past 417
        w.walk([a, k], person=(xy(k)[0], xy(k)[1] + 120))
        a = k
    w.walk(way("417", "401"), person=(xy("417")[0], xy("417")[1] + 120))
    w.carry("401", "417")
    t2 = w.put("417")
    w.walk(way("417", GOAL)).stay(4, GOAL)
    t = track(w, metafile(tmp_path / "ip", ["205", "417"], [GOAL] * 2, [1, 1]), tmp_path / "op", "cameras")
    b = trials(summary(t, tmp_path / "op"))[1]
    assert (abs(b[0] - t2) < .5 and b[2] == "normal reached goal") == start_is_right


@pytest.mark.parametrize("put_at, plan, holds", [
    (("205", "417", "318"), ("205", "417", "318"), True),       # as planned
    (("205", "417", "318"), ("205", "318", "417"), False),      # another order
    (("205", "110", "318"), ("205", "417", "318"), True),       # one wrong node: still trial by trial
    (("205", "205", "417"), ("205", "417", "318"), False),      # one false and one missed put-down
    (("205", "417"), ("205", "417", "318"), False),             # one missed
])
def test_put_downs_hold_a_trial_back_only_when_they_fit_the_plan(monkeypatch, put_at, plan, holds):
    from types import SimpleNamespace as N
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "1")
    put = [N(time=60. * k + 5, pos=STITCHED[n], node=n, last_pos=STITCHED[GOAL], later=()) for k, n in enumerate(put_at)]
    t = N(start_point=None, special_start_seconds={}, special_end_seconds={}, special_trials=[],
          unnormal_intervals=[], vid_fps=FPS, num_trials=len(plan), nodes_dict=STITCHED,
          start_nodes=list(plan), goal_nodes=[GOAL] * len(plan), cameras=N(putdowns=put))
    assert trial_order.starts(t) == ([1000. * p.time for p in put] if holds else None)


def test_a_surplus_put_down_is_left_out_only_when_the_rest_fits():
    """Rat1, 5 March 2026: led by hand in trial 1, which looked like a put-down on a bridge."""
    import putdowns as PD
    P = lambda *n: [PD.Putdown(300 * i, 60. * i, STITCHED[x], x, 20., STITCHED[GOAL]) for i, x in enumerate(n)]
    plan = lambda *n: ([STITCHED[x] for x in n], [STITCHED[GOAL]] * len(n))
    use = lambda put, *n: [p.node for p in PD.without_surplus(P(*put), *plan(*n))[0]]
    assert use(("205", "424", "417", "110"), "205", "110", "417") == ["205", "417", "110"]       # also in another order
    assert use(("205", "417", "110"), "205", "417", "110") == ["205", "417", "110"]
    assert len(use(("205", "417", "417", "110"), "205", "417", "110")) == 4                      # both fit equally: not decided
    near = P("205", "205", "417", "110")                     # the real case: 56 px beside a planned start node
    near[1].pos = (near[1].pos[0] - 56, near[1].pos[1])
    kept, gone = PD.without_surplus(near, *plan("205", "417", "110"))
    assert [p.time for p in kept] == [0., 120., 180.] and [p.time for p in gone] == [60.]
    assert len(use(("205", "424", "205", "110"), "205", "110", "417")) == 4                      # the rest does not fit


def test_a_right_metafile_is_not_changed(tmp_path, monkeypatch):
    w = as_run(PLAN)
    t, r, report = corrected(w, tmp_path, PLAN, monkeypatch)
    assert t.corrected_plan is None and "as planned" in report
    assert len(r["times"]) == len(PLAN)
    same(r, truth(w, tmp_path, PLAN))


@pytest.mark.parametrize("row", range(len(PLAN)))
def test_rat_put_on_another_node(tmp_path, monkeypatch, row):
    wrong = {"205": "219", "417": "404", "110": "119", "223": "204", "102": "112", "408": "420"}
    real = [(wrong[s] if i == row else s, g, k) for i, (s, g, k) in enumerate(PLAN)]
    w = as_run(real)
    t, r, report = corrected(w, tmp_path, PLAN, monkeypatch)
    assert "another node" in report
    assert len(r["times"]) == len(PLAN)
    same(r, truth(w, tmp_path, real))
    x = pd.read_excel(tmp_path / "cameras" / "RecordingMeta.xlsx")
    assert int(x.Start_Nodes[row]) == int(real[row][0]) and int(x.planned_start_node[row]) == int(PLAN[row][0])


@pytest.mark.parametrize("order", [(0, 2, 1, 3, 4, 5), (0, 5, 4, 1, 2, 3), (3, 0, 1, 2, 4, 5)])
def test_trials_in_another_order(tmp_path, monkeypatch, order):
    real = [PLAN[k] for k in order]
    w = as_run(real)
    t, r, report = corrected(w, tmp_path, PLAN, monkeypatch)
    assert "ANOTHER ORDER" in report
    assert len(r["times"]) == len(PLAN)
    same(r, truth(w, tmp_path, real))
    x = pd.read_excel(tmp_path / "cameras" / "RecordingMeta.xlsx")
    assert list(x.planned_row[:len(PLAN)].astype(int)) == [k + 1 for k in order]


def test_an_old_corrected_plan_does_not_stay_behind(tmp_path, monkeypatch):
    """Tracked with a wrong metafile, then the metafile was corrected by hand and the session tracked again."""
    real = [PLAN[1], PLAN[2], PLAN[4], PLAN[5]]
    w, plan = as_run(real), [("404", GOAL, 1), *real[1:]]
    corrected(w, tmp_path, plan, monkeypatch)
    assert (tmp_path / "cameras" / "trial_order" / "RecordingMeta.xlsx").exists()
    t, r, report = corrected(w, tmp_path, real, monkeypatch)
    assert "as planned" in report and not (tmp_path / "cameras" / "trial_order").exists()


def test_unsure_is_only_reported(tmp_path, monkeypatch):
    """One put-down too few: no decision, the plan stays."""
    w = as_run(PLAN[:1] + PLAN[2:])
    t, r, report = corrected(w, tmp_path, PLAN, monkeypatch)
    assert t.corrected_plan is None and "check by hand" in report


# --------------------------------------------------------------------- what the camera source tells the rules
def test_short_filled_gaps_count_as_seen_and_the_hand_does_not():
    w = World().walk(way("205", "211"), each=6.).carry("211", "110", seconds=4)
    c = w.source()
    f = c.f
    f.found[10:12], f.neck_from[10:12] = False, CF.FILLED
    rat, _, found, _ = c.look(10)
    assert rat is not None and found
    i = len(w.rat) - 3
    rat, people, found, _ = c.look(i)
    assert rat is None and found and len(people) == 1
    assert c.look(len(w.rat) + 5) == (None, [], False, [])


def test_files_for_the_later_steps(tmp_path):
    w = World().stay(5, "205", person="205")
    w.put("205")
    w.walk(way("205", GOAL)).stay(3, GOAL)
    track(w, metafile(tmp_path / "ip", ["205"], [GOAL], [1]), tmp_path / "op", "cameras")
    op = tmp_path / "op"
    full = pd.read_csv(op / "20260306_Rat1_Coordinates_Full_with_frames.csv")
    assert {"Head_Direction_deg", "Head_Error_deg", "MidBack_X", "snout_x", "tailbase_y", "Rat_Measured"} <= set(full.columns)
    cm = pd.read_csv(op / "20260306_Rat1_Tracking_cm.csv")
    assert len(cm) == len(full) == len(w.rat) and {"neck_x_cm", "head_direction_deg", "Trial_Num"} <= set(cm.columns)
    geo = json.loads((op / "20260306_Rat1_tracking_geometry.json").read_text())
    sys.path.insert(0, str(ROOT / "src"))
    from tools import session_geometry
    sx, sy, wide, high = session_geometry.scale(op)
    assert sx == sy == geo["px_per_m"] and wide == pytest.approx(1176 / sx) and high == pytest.approx(712 / sx)
    assert session_geometry.scale(tmp_path / "ip") == (1176 / 9, 712 / 5, 9., 5.)


def test_researcher_comes_back_into_view_beside_the_rat(tmp_path):
    """Rat1 20260330 trial 14: the rat sits at the edge, the researcher left the view close to it and
    comes back close to it. The trial ends when the rat is taken, not when the next one starts."""
    w = World().stay(5, "416", person="416")
    b = np.array(xy("416"))
    t0 = w.t
    for k in range(round(2 * FPS)):                                       # never seen farther than 150 px
        w._add(b, b + [-62 - 30 * k / (2 * FPS), 0])
    w.stay(8, "416")
    back = w.t
    w.stay(2, "416", person=(b[0] - 80, b[1]))
    w.stay(20)
    w.carry("416", "110")
    w.put("110")
    w.walk(way("110", GOAL)).stay(5, GOAL)
    x = metafile(tmp_path / "ip", ("416", "110"), [GOAL] * 2, [1, 1])
    r = summary(track(w, x, tmp_path / "op", "cameras"), tmp_path / "op")
    (s, e, why), second = trials(r)
    assert s == t0 and e == pytest.approx(back, abs=.1) and why == "researcher near rat 150px"
    assert second[2] == "normal reached goal"


@pytest.mark.parametrize("takes_it", [False, True])
def test_researcher_walks_past_the_rat(tmp_path, takes_it):
    """Rat1 20260401 trial 8: the researcher put the rat down and walked past it on the way out. The trial
    goes on to the goal; when he takes the rat there, it ends as before."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.stay(4, "205")
    b = np.array(xy("205"))
    near_ = None
    for k in range(round(3 * FPS)):                                       # from 400 px left to 400 px right, 100 px below
        x = -400 + 800 * k / (3 * FPS)
        if near_ is None and np.hypot(x, 100) <= 150:
            near_ = w.t
        w._add(b, b + [x, 100])
        if takes_it and x >= 0:
            break
    if takes_it:
        w.carry("205", "417", 15.)
    else:
        w.walk(way("205", GOAL)).stay(5, GOAL)
        w.carry(GOAL, "417")
    w.put("417")
    w.walk(way("417", GOAL)).stay(5, GOAL)
    x = metafile(tmp_path / "ip", ("205", "417"), [GOAL] * 2, [1, 1])
    first_, second = trials(summary(track(w, x, tmp_path / "op", "cameras"), tmp_path / "op"))
    assert first_[0] == t0 and second[2] == "normal reached goal"
    if takes_it:
        assert first_[2] == "researcher near rat 150px" and first_[1] == pytest.approx(near_, abs=.1)
    else:
        assert first_[2] == "normal reached goal" and first_[1] == first(w, GOAL, 25, t0)


@pytest.mark.parametrize("at_goal", [False, True])
def test_the_path_of_a_ten_minute_trial_ends_where_the_rat_is(tmp_path, at_goal):
    """The goal was added to the path when the ten minutes were over, also with the rat far from it."""
    w = World().stay(5, "205", person="205")
    t0 = w.put("205")
    w.walk(way("205", GOAL)).stay(5, GOAL)
    out = way(GOAL, "401")
    w.run_for(t0 + 560 - w.t, out)
    here = min(out, key=lambda n: np.hypot(*np.subtract(xy(n), w.rat[-1])))
    last = GOAL if at_goal else "401"
    if here != last:
        w.walk(way(here, last))
    w.stay(t0 + 620 - w.t, last)
    r = both_ways(w, tmp_path, ("205",), [GOAL], [4])
    (s, e, why), = trials(r)
    path = r["path"][0].strip(",").split(",")
    assert why == "NGL 10min timeout" and GOAL in path and path[-1] == last
