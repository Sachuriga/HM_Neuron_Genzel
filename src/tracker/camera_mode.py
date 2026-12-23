"""Step 4 on the 12 separate eye videos: everything between the videos and the trial rules.

    prepare(ip_folder, op_folder, ...)  ->  CameraSource

A CameraSource answers what the tracker asks per frame: where is the rat (its neck), where are
the researchers, what does the head do. The trial rules in TrackerYolov11.py are the same for both
modes; only this source differs.

Settings (hm_tracker_paths.txt):
  TRACK_MODE            cameras (default when the 12 eye videos are there) | stitched
  RAT_OUTLINE_PATH      outline detector for single cameras (.pt)
  KEYPOINT_MODEL_PATH   folder with keypoints.json (src/dlc/export_keypoint_model.py)
  KEYPOINT_MODELS       how many of its networks vote (default: "votes" in its keypoints.json, else 1)
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import camera_clock
import camera_fusion
from maze_geometry import MazeGeometry

FONT = cv2.FONT_HERSHEY_PLAIN
STANDS_UP_CM = 11.          # shown in the video above this height of the neck (walking: 3 to 7 cm)


def mode(ip=None):
    """TRACK_MODE, else: the 12 cameras when the session has their videos, the stitched picture when not."""
    m = os.environ.get("TRACK_MODE", "").strip().lower()
    if not m:
        m = "stitched" if ip and len(list(Path(ip).glob("eye??_*.mp4"))) < 12 else "cameras"
    if m not in ("stitched", "cameras"):
        raise SystemExit(f"TRACK_MODE={m}: use 'stitched' or 'cameras'")
    return m


def _setting(name, given=None, folder=False):
    p = Path(given or os.environ.get(name, "").strip() or "?")
    if not (p.is_dir() if folder else p.is_file()):
        raise SystemExit(f"TRACK_MODE = cameras needs {name} in hm_tracker_paths.txt (not found: '{p}')")
    return p


def session_seconds(op):
    """The clock of the session frames, written by step 2."""
    op = Path(op)
    hits = [op / "stitched_framewise_seconds.csv"] + sorted(p for p in op.glob("*_framewise_seconds.csv") if not p.name.startswith("._"))
    for f in hits:
        if f.exists():
            return pd.read_csv(f).iloc[:, 1].to_numpy(float), f
    raise SystemExit(f"no framewise_seconds.csv in {op}: run step 2 (LED sync) first")


def prepare(ip_folder, op_folder, stem, detector=None, keypoints=None, again=False, start=0, stop=None, say=print):
    """Clock, one pass over the 12 videos, one rat out of all views. What is already there from an
    earlier run (same videos, same models) is used again unless `again`."""
    ip, op = Path(ip_folder), Path(op_folder)
    g = MazeGeometry()
    time, clock_file = session_seconds(op)
    videos = {int(p.name[3:5]): p for p in sorted(ip.glob("eye??_*.mp4"))}
    if len(videos) != 12:
        raise SystemExit(f"{ip}: {len(videos)} eye videos, 12 are needed")
    views, picture, saved = op / f"{stem}_camera_views.npz", op / f"{stem}_maze.mp4", op / f"{stem}_camera_clock.npz"
    cuts = op / f"{stem}_rat_views.mp4"
    det = _setting("RAT_OUTLINE_PATH", detector)
    kp = _setting("KEYPOINT_MODEL_PATH", keypoints, folder=True)
    votes = int(os.environ.get("KEYPOINT_MODELS", "").strip() or 0) or int(
        json.loads((Path(kp) / "keypoints.json").read_text(encoding="utf-8")).get("votes") or 1)

    counts = check_videos(videos, say)
    delay = g.data["exposure_delay_s_per_px"]
    camera_delay = {int(q): v for q, v in g.data.get("camera_delay_s", {}).items()}
    clock = camera_clock.SessionClock.load(saved) if saved.exists() and not again else None
    if clock is None or clock.qc.get("calibration") != [delay, camera_delay_key(camera_delay)]:
        say("[cameras] putting the 12 cameras on the ephys clock ...", flush=True)
        try:
            clock = camera_clock.fit_session(ip, delay, camera_delay, say=say, session_time=time)
        except camera_clock.SyncError as e:
            raise SystemExit(f"\n*** The cameras cannot be put on the ephys clock: {e}\n*** Nothing was tracked.")
        clock.qc["calibration"] = [delay, camera_delay_key(camera_delay)]
        clock.save(saved)
    q = clock.qc
    say(f"[cameras] clock: cameras {q['spread_ms']['start']:.0f} to {q['spread_ms']['end']:.0f} ms apart (corrected); "
        f"LED against ephys, worst camera {max(map(abs, q['camera_error_ms'].values())):.1f} ms")
    # a camera that stopped early only ends the session for itself
    n = min(len(time), sorted(map(len, clock.cams.values()))[len(clock.cams) // 2] + 5)
    time = time[:n]
    index = {c: clock.frame_at(c, time) for c in clock.cams}
    whole = {c: (index[c] >= 0) | (time > t[-1]) for c, t in clock.cams.items()}
    lost = {c: round(float(np.mean(~v)), 3) for c, v in whole.items() if np.mean(~v) > .01}
    if lost:
        raise SystemExit(f"*** {clock_file.name} does not fit the camera clocks (frames without a partner: {lost}). Run step 2 again.")
    for c, t in clock.cams.items():
        if t[-1] < time[-1] - 2:
            say(f"[cameras] *** camera {c} stopped recording at {t[-1] / 60:.1f} min; the rat cannot be seen by it after that")

    want = dict(detector=fingerprint(det), keypoints=fingerprint(kp), votes=votes, videos=counts, picture=g.fingerprint(),
                start=start, stop=n if stop is None else min(stop, n))
    old = _saved(views) if views.exists() and picture.exists() and cuts.exists() and not again else None
    have = old and json.loads(str(old["info"])).get("made_with")
    if have and not same_times(old, clock, time):
        say("[cameras] the session clock changed since the videos were looked at (step 2 again, or repaired): looking again")
        have = None
    if have != want:
        import camera_tracker as ct
        cheap = dict(keypoints=0, votes=0, picture=0)               # what can be made again without looking at the videos
        if have and {**have, **cheap} == {**want, **cheap}:
            if (have["keypoints"], have["votes"]) != (want["keypoints"], want["votes"]):
                say("[cameras] another keypoint model than last time: using it on the kept cut-outs")
                ct.new_keypoints(views, cuts, ct.KeypointModel(kp, max_models=votes), say)
            if have.get("picture") != want["picture"]:
                say("[cameras] another calibration than last time: drawing the maze picture again")
                tmp = op / f"{stem}_running_maze.mp4"
                ct.new_picture(videos, index, g, tmp, start, stop, say=say)
                os.replace(tmp, picture)
            info = json.loads(str(np.load(views)["info"]))
        else:
            moved = check_cameras(videos, g, say)
            tmp = [op / f"{stem}_running_{k}.mp4" for k in ("maze", "views")]
            info = ct.track_views(videos, index, views, ct.OutlineDetector(det), ct.KeypointModel(kp, max_models=votes), g,
                                  video_file=tmp[0], cuts_file=tmp[1], start=start, stop=stop, say=say)
            info["moved_px"] = moved
            os.replace(tmp[0], picture)
            os.replace(tmp[1], cuts)
        z = dict(np.load(views))
        z["info"] = json.dumps({**info, "made_with": want})      # last: marks the result as complete
        camera_clock.save_npz(views, **z)
    v = dict(np.load(views))
    return CameraSource(camera_fusion.fuse(v, clock, time, g, say=say), g, clock, picture, start, cuts, v)


def fingerprint(path):
    """Says whether a model is still the same one: name and content of its files."""
    path = Path(path)
    files = sorted(p for p in path.iterdir() if p.is_file()) if path.is_dir() else [path]
    h = hashlib.md5()
    for f in files:
        h.update(f.name.encode())
        with open(f, "rb") as fh:
            h.update(fh.read(1 << 20))
            h.update(str(f.stat().st_size).encode())
            fh.seek(max(f.stat().st_size - (1 << 20), 0))
            h.update(fh.read())
    return f"{path.name} {h.hexdigest()[:12]}"


def check_videos(videos, say=print):
    """{camera: pictures in the video}. Every row of the .meta file is one picture; a video that is
    broken or shorter would shift all its pictures in time, or leave the camera blind."""
    out, bad = {}, []
    for q, p in videos.items():
        cap = cv2.VideoCapture(str(p))
        out[str(q)] = have = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        cap.release()
        with open(p.with_suffix(".meta"), "rb") as f:
            rows = sum(b.count(b"\n") for b in iter(lambda: f.read(1 << 20), b"")) - 1
        if abs(have - rows) > 1:
            bad.append(f"camera {q}: {have} pictures in the video, {rows} in the .meta file")
    if bad:
        raise SystemExit("*** These videos are broken or incomplete, their times would be wrong:\n    " + "\n    ".join(bad)
                         + "\n*** Nothing was tracked.")
    return out


def _saved(views):
    """The result of an earlier run, or None when it was broken off while it was written."""
    try:
        z = np.load(views)
        return {k: z[k] for k in ("info", "view_frame", "view_camera", "view_eye_frame")}
    except Exception:
        return None


def same_times(views, clock, time, limit=.75 / 30):
    """Do the pictures of an earlier run still belong to their session frames?"""
    f, q, e = views["view_frame"], views["view_camera"].astype(int), views["view_eye_frame"]
    if not len(f):
        return True
    if f.max() >= len(time):
        return False
    late = np.concatenate([np.abs(clock.cams[c][e[q == c]] - time[f[q == c]]) for c in np.unique(q)])
    return bool(np.mean(late > limit) < .001)


def camera_delay_key(delays):
    """The camera delays of the calibration in a form that a file gives back unchanged."""
    return [round(1e6 * delays[q]) for q in sorted(delays)]


def check_cameras(videos, g, say=print, limit=6.):
    """Has a camera been moved since the calibration? Compares picture details with the reference
    pictures (src/tools/maze_reference_2026/). Returns {camera: shift in px}; stops above `limit`, and
    when a camera cannot be compared at all (CAMERA_CHECK=0 goes on in that case)."""
    ref = Path(__file__).resolve().parent.parent / "tools" / "maze_reference_2026"
    out = {}
    orb = cv2.ORB_create(2500)
    clahe = cv2.createCLAHE(3, (8, 8))
    for q, p in videos.items():
        r = cv2.imread(str(ref / f"eye{q:02d}.png"), 0)
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        pics = []
        for i in np.linspace(n * .1, n * .9, 7).astype(int) // 250 * 250:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, f = cap.read()
            if ok:
                pics.append(cv2.cvtColor(cv2.rotate(f, cv2.ROTATE_180) if q >= 7 else f, cv2.COLOR_BGR2GRAY))
        if r is None or not pics:
            continue
        now = np.median(np.stack(pics), 0).astype(np.uint8)
        mask = np.zeros_like(r)
        mask[84:716] = 255
        k1, d1 = orb.detectAndCompute(clahe.apply(r), mask)
        k2, d2 = orb.detectAndCompute(clahe.apply(now), mask)
        if d1 is None or d2 is None:
            continue
        m = cv2.BFMatcher(cv2.NORM_HAMMING, True).match(d1, d2)
        a = np.float32([k1[x.queryIdx].pt for x in m])
        b = np.float32([k2[x.trainIdx].pt for x in m])
        H = None
        for reach in (60, 1000):                                      # far away only when nothing fits near by
            near = np.hypot(*(a - b).T) < reach
            if near.sum() < 12:
                continue
            H, ok = cv2.estimateAffinePartial2D(a[near], b[near], ransacReprojThreshold=2.5, maxIters=4000)
            if H is not None and ok.sum() >= 20:
                break
            H = None
        if H is None:
            continue
        c = np.array([[100, 200], [500, 200], [100, 600], [500, 600]], float)
        out[str(q)] = round(float(np.hypot(*((c @ H[:, :2].T + H[:, 2]) - c).T).max()), 2)
    bad = {q: v for q, v in out.items() if v > limit}
    say(f"[cameras] position of the cameras against the calibration, largest shift {max(out.values(), default=0):.1f} px")
    unknown = [q for q in videos if str(q) not in out]
    if unknown and not bad:
        text = f"The position of camera {', '.join(map(str, unknown))} cannot be compared with the calibration"
        if os.environ.get("CAMERA_CHECK", "").strip() != "0":
            raise SystemExit(f"*** {text}: moved far, exchanged, or a very dark picture.\n*** Look at the video. "
                             "If the camera hangs as always, set CAMERA_CHECK=0 and run again.")
        say(f"[cameras] *** {text}; going on because of CAMERA_CHECK=0")
    if bad:
        raise SystemExit("*** These cameras hang differently than in the calibration (shift in px): "
                         + ", ".join(f"camera {q}: {v:.0f}" for q, v in bad.items())
                         + "\n*** Positions in the maze would be wrong. Calibrate again before tracking.")
    return out


class CameraSource:
    """What the tracker asks, per session frame. Positions in pixels of the tracking picture."""

    def __init__(self, fused, geometry, clock, video, start=0, cuts=None, views=None):
        self.f, self.g, self.clock, self.video, self.start = fused, geometry, clock, Path(video), start
        self.cuts = cv2.VideoCapture(str(cuts)) if cuts is not None and Path(cuts).exists() else None
        self.cut_at = 0
        self.corner = views["view_corner"] if self.cuts is not None else None
        self.view_camera = views["view_camera"] if self.cuts is not None else None
        self.neck_px = geometry.to_picture(fused.neck)
        self.back_px = geometry.to_picture(fused.midback)
        self.nodes = geometry.node_pixels()
        self.lengths = geometry.lengths_m()

    def look(self, i):
        """(neck or None, [centres of researchers], found: is there a rat at all, [researcher boxes]).
        A short gap that was filled (camera_fusion.FILL_S) counts as seen."""
        f = self.f
        if not 0 <= i < len(f.time):
            return None, [], False, []
        boxes = f.researchers[i]
        centres = [(int((a + c) / 2), int((b + d) / 2)) for a, b, c, d in boxes]
        rat = None
        if not f.held[i] and np.isfinite(self.neck_px[i]).all():
            rat = (int(round(self.neck_px[i, 0])), int(round(self.neck_px[i, 1])))
        return rat, centres, bool(f.found[i]) or rat is not None, boxes

    # ------------------------------------------------------------- picture
    def draw(self, frame, i):
        """Neck, mid back and head direction on the rat; thin frames around researchers."""
        f = self.f
        if not 0 <= i < len(f.time):
            return
        for a, b, c, d in f.researchers[i]:
            cv2.rectangle(frame, (int(a), int(b)), (int(c), int(d)), (150, 150, 150), 1)
            cv2.putText(frame, "researcher", (int(a) + 3, int(b) + 12), FONT, .8, (200, 200, 200), 1, cv2.LINE_AA)
        p = self.neck_px[i]
        if not np.isfinite(p).all():
            return
        s = 16
        at = lambda q: (int(round(q[0] * s)), int(round(q[1] * s)))
        if np.isfinite(self.back_px[i]).all():
            cv2.line(frame, at(self.back_px[i]), at(p), (255, 200, 0), 1, cv2.LINE_AA, 4)
        h = np.radians(f.head_deg[i])
        if np.isfinite(h):
            e = p + np.array([np.cos(h), -np.sin(h)]) * 26
            cv2.arrowedLine(frame, at(p), at(e), (0, 0, 255), 2, cv2.LINE_AA, 4, .35)
        cv2.circle(frame, at(p), 3 * s, (0, 255, 0) if not f.held[i] else (0, 200, 255), -1, cv2.LINE_AA, 4)
        self._close_up(frame, i)

    def _close_up(self, frame, i, corner=(958, 414), side=212):
        """The rat enlarged, from the camera that sees it best, with its points and head direction."""
        f = self.f
        k = f.best_view[i]
        if self.cuts is None or k < 0:
            return
        if k < self.cut_at or k > self.cut_at + 600:
            self.cuts.set(cv2.CAP_PROP_POS_FRAMES, int(k))
            self.cut_at = int(k)
        while self.cut_at < k and self.cuts.grab():
            self.cut_at += 1
        ok, w = self.cuts.read()
        self.cut_at += 1
        if not ok:
            return
        z = side / w.shape[0]
        w = cv2.resize(w, (side, side), interpolation=cv2.INTER_CUBIC)
        q = int(self.view_camera[k])
        h = f.z[i] if f.z is not None else np.array([self.g.heights.get(n, self.g.heights["default"]) for n in f.points])
        uv = (self.g.maze_to_camera(q, f.xy[i], h) - self.corner[k] + .5) * z
        for j, (u, v) in enumerate(uv):
            if np.isfinite(u) and np.isfinite(v):
                cv2.circle(w, (int(u), int(v)), 2, (255, 200, 0) if j > 3 else (0, 220, 255), -1, cv2.LINE_AA)
        a = np.radians(f.head_deg[i])
        if np.isfinite(a) and np.isfinite(f.neck[i]).all():
            two = f.neck[i] + np.array([[0, 0], [np.cos(a), -np.sin(a)]]) * [[1.], [11.]]
            n, e = (self.g.maze_to_camera(q, two, h[f.points.index("neck")]) - self.corner[k] + .5) * z
            if np.isfinite([*n, *e]).all():
                cv2.arrowedLine(w, (int(n[0]), int(n[1])), (int(e[0]), int(e[1])), (0, 0, 255), 2, cv2.LINE_AA, 0, .25)
                cv2.circle(w, (int(n[0]), int(n[1])), 4, (0, 255, 0), -1, cv2.LINE_AA)
        cv2.rectangle(w, (0, 0), (side - 1, side - 1), (200, 200, 200), 1)
        head = f"head {f.head_deg[i]:.0f} deg" if np.isfinite(f.head_deg[i]) else "head ?"
        cv2.putText(w, f"cam {q}  {head}", (6, 15), FONT, .95, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(w, f"cam {q}  {head}", (6, 15), FONT, .95, (255, 255, 255), 1, cv2.LINE_AA)
        if f.neck_height[i] > STANDS_UP_CM:                   # NaN compares False
            up = f"stands up, neck {f.neck_height[i]:.0f} cm"
            cv2.putText(w, up, (6, side - 8), FONT, .95, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(w, up, (6, side - 8), FONT, .95, (80, 230, 255), 1, cv2.LINE_AA)
        x, y = corner
        frame[y:y + side, x:x + side] = w

    # ------------------------------------------------------------- files
    def columns(self, frames):
        """More columns for <session>_Coordinates_Full.csv, one row per session frame."""
        f = self.f
        i = np.asarray(frames, int)
        ok = (i >= 0) & (i < len(f.time))
        j = np.where(ok, i, 0)
        nan = lambda a: np.where(ok, a[j], np.nan)
        d = {"MidBack_X": nan(self.back_px[:, 0]).round(2), "MidBack_Y": nan(self.back_px[:, 1]).round(2),
             "Head_Direction_deg": nan(f.head_deg).round(1), "Head_Error_deg": nan(f.head_err).round(1), "Rat_Certainty": nan(f.conf).round(3),
             "Neck_Height_cm": nan(f.neck_height).round(1), "Neck_From": np.where(ok, f.neck_from[j], 0), "Cameras_Used": np.where(ok, f.n_cams[j], 0),
             "Cameras_Apart_cm": nan(f.apart).round(2), "Rat_In_Hand": np.where(ok, f.held[j], False).astype(int)}
        return pd.DataFrame(d)

    def points_around_midbrain(self, frames):
        """All body points in cm on the axes of the maze map, midbrain = (0, 0): the columns
        <point>_x / <point>_y that create_nwb.py stores as DLC_Position."""
        f = self.f
        i = np.asarray(frames, int)
        ok = (i >= 0) & (i < len(f.time))
        rel = f.xy - f.xy[:, [f.points.index("midbrain")]]
        d = {}
        for k, n in enumerate(f.points):
            for c, a in enumerate("xy"):
                d[f"{n}_{a}"] = np.where(ok, rel[np.where(ok, i, 0), k, c], np.nan).round(2)
        return pd.DataFrame(d)

    def table_cm(self, trial=None):
        """Everything in real centimetres on the maze map, one row per session frame."""
        f = self.f
        t = {"Frame_Index": np.arange(len(f.time)), "Seconds": f.time.round(5)}
        if trial is not None:
            t["Trial_Num"] = trial
        t.update({"neck_x_cm": f.neck[:, 0].round(2), "neck_y_cm": f.neck[:, 1].round(2),
                  "neck_height_cm": f.neck_height.round(1),
                  "midback_x_cm": f.midback[:, 0].round(2), "midback_y_cm": f.midback[:, 1].round(2),
                  "head_direction_deg": f.head_deg.round(1), "head_error_deg": f.head_err.round(1), "neck_from": f.neck_from, "head_from": f.head_from,
                  "certainty": f.conf.round(3), "cameras": f.n_cams, "cameras_apart_cm": f.apart.round(2),
                  "in_hand": f.held.astype(int)})
        for k, n in enumerate(f.points):          # the points as they were seen; "neck" above is the position, with short gaps filled
            c = f"{n}_seen" if n == "neck" else n
            t[f"{c}_x_cm"], t[f"{c}_y_cm"], t[f"{n}_p"] = f.xy[:, k, 0].round(2), f.xy[:, k, 1].round(2), f.p[:, k].round(2)
        return pd.DataFrame(t)

    def write_geometry(self, path):
        """The scale and the node positions of this session's tracking picture, for the later steps."""
        g = self.g
        Path(path).write_text(json.dumps(dict(
            track_mode="cameras", px_per_m=round(100 * g.px_per_cm, 4), origin_px=g.origin.round(3).tolist(),
            picture=[1176, 712], nodes_px={n: list(p) for n, p in self.nodes.items()},
            position="neck", head_direction="degrees, 0 = right on the maze map, 90 = up, counter-clockwise",
            clock=self.clock.qc, calibration=g.data["made_on"]), indent=1), encoding="utf-8")
