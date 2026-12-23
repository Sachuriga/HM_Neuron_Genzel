"""TRACK_MODE = cameras: broken videos, repeated runs, an earlier result that no longer fits. All of
these gave wrong numbers without a message before they were found in a review."""
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "tracker", ROOT / "src", ROOT):
    sys.path.insert(0, str(p))

import camera_clock as K
import camera_fusion as CF
import camera_mode as CM
from maze_geometry import MazeGeometry


# ------------------------------------------------------------ videos and earlier results
def _video(path, n, rows=None):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i % 255, np.uint8))
    w.release()
    path.with_suffix(".meta").write_text("name,frame_index\n" + "".join(f"x,{i}\n" for i in range(n if rows is None else rows)))
    return path


def test_a_video_shorter_than_its_meta_file_stops_the_run(tmp_path):
    good = {1: _video(tmp_path / "eye01_a.mp4", 40), 2: _video(tmp_path / "eye02_a.mp4", 40)}
    assert CM.check_videos(good) == {"1": 40, "2": 40}
    with pytest.raises(SystemExit, match="camera 3: 40 pictures in the video, 55"):
        CM.check_videos({**good, 3: _video(tmp_path / "eye03_a.mp4", 40, rows=55)})
    broken = _video(tmp_path / "eye04_a.mp4", 40)
    broken.write_bytes(broken.read_bytes()[:300])
    with pytest.raises(SystemExit, match="camera 4: 0 pictures"):
        CM.check_videos({4: broken})


def test_another_model_with_the_same_name_is_noticed(tmp_path):
    m = tmp_path / "model.pt"
    m.write_bytes(b"a" * 5_000_000)
    a = CM.fingerprint(m)
    assert a == CM.fingerprint(m)
    m.write_bytes(b"a" * 4_999_999 + b"b")
    assert CM.fingerprint(m) != a
    d = tmp_path / "kp"
    d.mkdir()
    (d / "keypoints.json").write_text("{}")
    b = CM.fingerprint(d)
    (d / "keypoints.json").write_text('{"x": 1}')
    assert CM.fingerprint(d) != b


def test_a_changed_session_clock_is_noticed():
    n = 3000
    t = np.arange(n) / 30.006
    clock = K.SessionClock({q: t + .01 * q for q in range(1, 13)}, 3.96e-5)
    f = np.repeat(np.arange(100, 2900), 2)
    q = np.tile([3, 8], 2800)
    v = dict(view_frame=f, view_camera=q, view_eye_frame=np.array([clock.frame_at(int(c), t[i:i + 1])[0] for i, c in zip(f, q)]))
    assert CM.same_times(v, clock, t)
    assert CM.same_times(v, clock, t + .004)                 # a few ms: the positions are moved in time anyway
    assert not CM.same_times(v, clock, t + .1)
    assert not CM.same_times(v, clock, t + .4)
    assert not CM.same_times(v, clock, t[:2000])
    late = t.copy()
    late[1500:] += .1                                        # changed in the second half only
    assert not CM.same_times(v, clock, late)


def test_what_is_looked_at_again(tmp_path, monkeypatch):
    """The whole of prepare(), without videos and networks: which part is done again after which change."""
    import types
    ip, op = tmp_path / "ip", tmp_path / "op"
    ip.mkdir()
    op.mkdir()
    n = 200
    t = np.arange(n) / 30.006 + 3
    clock = K.SessionClock({q: t + .001 * q for q in range(1, 13)}, 3.96e-5, dict(spread_ms=dict(start=1, end=2), camera_error_ms={"1": .1}))
    did = []
    for q in range(1, 13):
        (ip / f"eye{q:02d}_a.mp4").write_bytes(b"")
    (op / "stitched_framewise_seconds.csv").write_text("Frame,Seconds\n" + "".join(f"{i},{x}\n" for i, x in enumerate(t)))
    det, kp = tmp_path / "rat.pt", tmp_path / "kp"
    det.write_bytes(b"1")
    kp.mkdir()
    (kp / "keypoints.json").write_text("{}")
    counts = {str(q): n for q in range(1, 13)}

    def track_views(videos, index, views, *a, video_file, cuts_file, **k):
        did.append("videos")
        video_file.write_bytes(b"p")
        cuts_file.write_bytes(b"c")
        f = np.arange(20, 150)
        info = dict(points=[], x=1)
        K.save_npz(views, view_frame=f, view_camera=np.full(len(f), 3), view_eye_frame=index[3][f], info=json.dumps(info))
        return info

    fake = types.SimpleNamespace(track_views=track_views, new_keypoints=lambda *a: did.append("keypoints"),
                                 new_picture=lambda v, i, g, file, *a, **k: (did.append("picture"), file.write_bytes(b"q")),
                                 KeypointModel=lambda *a, **k: None, OutlineDetector=lambda *a: None)
    monkeypatch.setitem(sys.modules, "camera_tracker", fake)
    monkeypatch.setattr(CM, "check_videos", lambda v, say=None: dict(counts))
    monkeypatch.setattr(CM, "check_cameras", lambda *a: {})
    monkeypatch.setattr(K, "fit_session", lambda *a, **k: (did.append("clock"), clock)[1])
    monkeypatch.setattr(CF, "fuse", lambda *a, **k: None)
    monkeypatch.setattr(CM, "CameraSource", lambda *a: "source")

    def go(**k):
        did.clear()
        assert CM.prepare(ip, op, "s", det, kp, say=lambda *a, **k: None, **k) == "source"
        return list(did)

    assert go() == ["clock", "videos"]
    assert go() == []                                                   # nothing changed: only the trials
    (kp / "keypoints.json").write_text('{"new": 1}')
    assert go() == ["keypoints"] and go() == []
    monkeypatch.setattr(MazeGeometry, "fingerprint", lambda self: "another calibration")
    assert go() == ["picture"] and go() == []
    det.write_bytes(b"2")
    assert go() == ["videos"] and go() == []
    counts["4"] += 7                                                    # other videos
    assert go() == ["videos"] and go() == []
    (op / "stitched_framewise_seconds.csv").write_text("Frame,Seconds\n" + "".join(f"{i},{x + .1}\n" for i, x in enumerate(t)))
    assert go() == ["videos"] and go() == []                            # step 2 was repeated and gives other times
    assert go(again=True) == ["clock", "videos"]
    (op / "s_camera_views.npz").write_bytes(b"broken off")
    assert go() == ["videos"]


def test_half_a_file_counts_as_none(tmp_path):
    p = tmp_path / "x_camera_views.npz"
    K.save_npz(p, info="{}", view_frame=np.arange(3), view_camera=np.arange(3), view_eye_frame=np.arange(3))
    assert CM._saved(p) is not None and [x.name for x in tmp_path.iterdir()] == [p.name]
    p.write_bytes(p.read_bytes()[:200])
    assert CM._saved(p) is None


def test_the_seconds_file_is_not_a_mac_sidecar(tmp_path):
    (tmp_path / "._20260306_Rat1_framewise_seconds.csv").write_bytes(b"\0\1\2")
    (tmp_path / "20260306_Rat1_framewise_seconds.csv").write_text("Frame,Seconds\n0,1.5\n1,2.5\n")
    t, f = CM.session_seconds(tmp_path)
    assert t.tolist() == [1.5, 2.5] and not f.name.startswith("._")


# ------------------------------------------------------------ position of the cameras
def test_moved_exchanged_and_dark_cameras_stop_the_run(tmp_path, monkeypatch):
    ref = ROOT / "src" / "tools" / "maze_reference_2026"
    pics = {q: cv2.imread(str(ref / f"eye{q:02d}.png")) for q in (3, 4, 9)}
    show = {}

    class Cap:
        def __init__(self, name):
            self.q = int(Path(name).name[3:5])

        def get(self, what):
            return 5000

        def set(self, *a):
            pass

        def read(self):
            f = show[self.q]
            return True, cv2.rotate(f, cv2.ROTATE_180) if self.q >= 7 else f

    monkeypatch.setattr(CM.cv2, "VideoCapture", Cap)
    videos = {q: tmp_path / f"eye{q:02d}_a.mp4" for q in pics}
    show.update(pics)
    out = CM.check_cameras(videos, None, say=lambda *a: None)
    assert set(out) == {"3", "4", "9"} and max(out.values()) < .5
    for dx, dy in ((8, 0), (40, 10), (110, 60)):             # the last one was skipped in silence
        show[4] = cv2.warpAffine(pics[4], np.float32([[1, 0, dx], [0, 1, dy]]), (600, 800))
        with pytest.raises(SystemExit, match="camera 4"):
            CM.check_cameras(videos, None, say=lambda *a: None)
    show.update({3: pics[9], 4: pics[4], 9: pics[3]})        # two cameras exchanged
    with pytest.raises(SystemExit, match="camera (3|9)"):
        CM.check_cameras(videos, None, say=lambda *a: None)
    show.update({3: pics[3], 9: np.zeros_like(pics[9])})     # nothing to be seen
    with pytest.raises(SystemExit, match="CAMERA_CHECK=0"):
        CM.check_cameras(videos, None, say=lambda *a: None)
    monkeypatch.setenv("CAMERA_CHECK", "0")
    assert set(CM.check_cameras(videos, None, say=lambda *a: None)) == {"3", "4"}


# ------------------------------------------------------------ clock without the red LED
def _session(monkeypatch, tmp_path, pc_ahead, red=True):
    """12 cameras whose computer clock is `pc_ahead` seconds ahead of the ephys."""
    n = 30000
    clocks = {q: K.CameraClock(q, 1000. + np.arange(n) / 30.006 + .003 * q + pc_ahead, .5, 0) for q in range(1, 13)}
    pulses = {c: np.arange(3., 1000., p) for c, p in K.PERIOD.items()}
    monkeypatch.setattr(K, "read_all_clocks", lambda ip: clocks)
    monkeypatch.setattr(K, "_dio_files", lambda ip: {c: c for c in K.PERIOD})
    head = dict(Clockrate="30000", System_time_at_creation="1000000", First_timestamp="0", Timestamp_at_creation="0")
    monkeypatch.setattr(K, "read_dio", lambda f: (pulses[f], f, head))
    monkeypatch.setattr(K, "pulse_middles", lambda t, s: t)
    rng = np.random.default_rng(0)

    def led(video, clock, *a):
        q = clock.camera
        if q in (5, 6):
            return {}
        see = lambda c: pulses[c][5:-5] + 1000. + pc_ahead + rng.normal(0, .001, len(pulses[c]) - 10)
        return {c: (299.5, 100, [see(c), see(c)]) for c in (("blue", "red") if red else ("blue",))}

    monkeypatch.setattr(K, "led_pulses", led)
    for q in range(1, 13):
        (tmp_path / f"eye{q:02d}_a.mp4").write_bytes(b"")
    true = np.arange(n) / 30.006 + .003 * 6.5
    return true


@pytest.mark.parametrize("pc_ahead", [.15, -.09, .35, -.55, .9])
def test_red_or_step_2_tell_which_blink_it_is(tmp_path, monkeypatch, pc_ahead):
    quiet = dict(say=lambda *a, **k: None)
    true = _session(monkeypatch, tmp_path, pc_ahead)
    c = K.fit_session(tmp_path, 0., {}, **quiet)
    assert abs(np.mean([c.cams[q][500] for q in c.cams]) - true[500]) < .002
    true = _session(monkeypatch, tmp_path, pc_ahead, red=False)
    c = K.fit_session(tmp_path, 0., {}, session_time=true + .1, **quiet)          # step 2 may be 0.1 s off
    assert abs(np.mean([c.cams[q][500] for q in c.cams]) - true[500]) < .002
    with pytest.raises(K.SyncError, match="red LED"):
        K.fit_session(tmp_path, 0., {}, **quiet)
    with pytest.raises(K.SyncError, match="between two blinks"):
        K.fit_session(tmp_path, 0., {}, session_time=true + .2, **quiet)


# ------------------------------------------------------------ hand and researchers
def test_one_free_frame_while_the_rat_is_carried_is_still_the_hand():
    import test_camera_mode as A
    g = MazeGeometry()
    clock = K.SessionClock({3: np.arange(300) / 30.006, 4: np.arange(300) / 30.006}, 3.96e-5)
    time = np.arange(5, 95) / 30.006
    v = A._views(g, clock, lambda t: g.nodes["302"] + [5 + 6 * t, 0], lambda t: 0., (3,), time, held=.5, drop={(3, i) for i in range(50, 54)})
    v["view_held"][(v["view_frame"] == 30)] = 0              # the outline misses the hand once
    v["view_held"][v["view_frame"] >= 70] = 0                # put down
    o = CF.fuse(v, clock, time, g, say=None)
    assert o.held[:70].all() and np.isfinite(o.neck[50:54]).all()
    assert not o.held[70:].any() and o.found[70:].all()


@pytest.mark.parametrize("seconds, person, hand", [(.1, 5, True), (.8, 5, True), (1.4, 5, False), (.3, 60, False)])
def test_let_go_means_free_for_a_second(seconds, person, hand):
    """Seen free for a moment above the maze, 4 s before the rat is really put down."""
    import test_camera_mode as A
    g = MazeGeometry()
    clock = K.SessionClock({3: np.arange(600) / 30.006}, 3.96e-5)
    time = np.arange(5, 405) / 30.006
    k = round(seconds * 30)
    x0, y0, _, _, part = g.mosaic_maps()[3]                  # a node well inside this camera's part of the maze picture
    at = min((g.nodes[n] for n, p in g.node_pixels().items() if n[0] != "5"),
             key=lambda q: np.hypot(*(g.to_picture(q) - [x0 + part.shape[1] / 2, y0 + part.shape[0] / 3])))
    v = A._views(g, clock, lambda t: at, lambda t: 0., (3,), time, drop={(3, i) for i in range(400) if not (100 <= i < 100 + k or i >= 220)})
    c = at + [0, person + 30]                                # the box of a researcher, its edge `person` cm away
    uv = g.maze_to_camera(3, np.array([[c[0] + a, c[1] + b] for a in (-30, 30) for b in (-30, 30)]), g.heights["picture"])
    v["finds"] = np.array([[i, 3, 2, .9, *uv.min(0), *uv.max(0), 0, 0, 0, 0] for i in range(0, 400, 2)])
    o = CF.fuse(v, clock, time, g, say=None)
    assert o.held[100:100 + k].all() == hand and not o.held[225:].any() and o.found[225:].all()


def test_two_persons_in_one_camera_stay_two():
    g = MazeGeometry()
    f = [[6, 9, 2, .9, x, 500, x + 90, 640, 0, 0, 0, 0] for x in (120, 212)]
    r = CF.researchers(np.array(f, float), g, 10, 2)
    assert len(r[6]) == 2
    twice = [[6, 9, 2, .9, 120, 500, 250, 640, 0, 0, 0, 0], [6, 9, 2, .6, 125, 560, 250, 645, 0, 0, 0, 0]]
    assert len(CF.researchers(np.array(twice, float), g, 10, 2)[6]) == 1          # the same person found twice


def test_an_unsure_frame_between_sure_ones_is_filled():
    import test_camera_mode as A
    g = MazeGeometry()
    clock = K.SessionClock({3: np.arange(300) / 30.006}, 3.96e-5)
    time = np.arange(5, 95) / 30.006
    path = lambda t: g.nodes["302"] + [5 + 12 * t, 0]
    v = A._views(g, clock, path, lambda t: 0., (3,), time)
    for a, b, points in ((30, 33, slice(None)), (50, 70, [4])):       # all points unsure for 0.1 s; only the neck for 0.7 s
        m = np.flatnonzero((v["view_frame"] >= a) & (v["view_frame"] < b))
        for r in m:
            v["view_xy"][r][points] += [0, 16]
            v["view_p"][r][points] = .4
    o = CF.fuse(v, clock, time, g, say=None)
    want = np.array([path(t) for t in time])
    assert np.linalg.norm(o.neck - want, axis=1).max() < .5
    assert (o.neck_from[30:33] == CF.FILLED).all() and (o.neck_from[52:68] == CF.FROM_OTHER_POINTS).all()


def test_cameras_are_counted_not_finds():
    import test_camera_mode as A
    g = MazeGeometry()
    clock = K.SessionClock({3: np.arange(300) / 30.006}, 3.96e-5)
    time = np.arange(5, 40) / 30.006
    v = A._views(g, clock, lambda t: g.nodes["302"] + [5, 0], lambda t: 0., (3,), time)
    twice = {k: (np.concatenate([x, x]) if isinstance(x, np.ndarray) and k.startswith("view") else x) for k, x in v.items()}
    o = CF.fuse(twice, clock, time, g, say=None)
    assert (o.n_cams[o.found] == 1).all()


# ------------------------------------------------------------ back to the stitched picture, stopped runs
def test_tracking_again_in_the_stitched_picture_drops_the_camera_scale(tmp_path, monkeypatch):
    import test_trial_rules as B
    from tools import session_geometry
    for name in ("imshow", "namedWindow", "resizeWindow", "destroyAllWindows", "putText", "circle", "line", "polylines", "rectangle", "arrowedLine"):
        monkeypatch.setattr(B.T.cv2, name, lambda *a, **k: None)
    monkeypatch.setattr(B.T.cv2, "waitKey", lambda *a: -1)
    monkeypatch.setattr(B.T.cv2, "VideoCapture", B.NoVideoFile)
    monkeypatch.setattr(B.T.cv2, "resize", lambda f, *a, **k: f)
    monkeypatch.setattr(B.T, "ThreadedVideoWriter", B.NoWriter)
    monkeypatch.setattr(B.T.Tracker, "compute_motion", lambda self, f: True)
    monkeypatch.setattr(B.T.Tracker, "_close_excel_if_open", lambda self, p: None)
    monkeypatch.setenv("TRIAL_ORDER_CHECK", "0")
    w = B.World().stay(3, "205", person="205")
    w.put("205")
    w.walk(B.way("205", B.GOAL)).stay(1, B.GOAL)
    x, op = B.metafile(tmp_path / "ip", ["205"], [B.GOAL], [1]), tmp_path / "op"
    B.track(w, x, op, "cameras")
    assert session_geometry.read(op) is not None
    B.track(w, x, op, "stitched")
    assert session_geometry.read(op) is None and session_geometry.scale(op) == (1176 / 9, 712 / 5, 9., 5.)
    assert not list(op.glob("*_with_frames.csv")) and not list(op.glob("*_Tracking_cm.csv"))


@pytest.mark.parametrize("mode, exit_code, plots", [("cameras", 1, False), ("cameras", 0, True), ("stitched", 1, True)])
def test_nothing_is_rebuilt_after_a_stop(tmp_path, monkeypatch, mode, exit_code, plots):
    import runner
    ip, op, ran = tmp_path / "ip1", tmp_path / "op1", []
    ip.mkdir()
    (ip / "stitched.mp4").write_bytes(b"")
    monkeypatch.setenv("TRACK_MODE", mode)
    monkeypatch.chdir(ROOT)

    def run(cmd, cwd=None, out=None):
        ran.append(" ".join(map(str, cmd)))
        return exit_code if "TrackerYolov11" in ran[-1] else 0

    monkeypatch.setattr(runner, "run", run)
    with open(tmp_path / "log.txt", "w") as out:
        runner.run_worker(ip, op, "45", out)
    assert any("TrackerYolov11" in r for r in ran)
    assert any("plot_trials" in r for r in ran) == plots and any("create_nwb" in r for r in ran) == plots
