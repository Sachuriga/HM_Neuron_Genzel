"""Step 4 on the 12 separate eye videos (TRACK_MODE = cameras), part 1: one pass over the videos.

For every session frame i (the frames of stitched_framewise_seconds.csv, so Frame_Index keeps its
meaning) the picture nearest in time is taken from each camera. Then

  * the outline detector looks at all 12 pictures, every DETECT_EVERY frames: rat, researcher;
  * the keypoint model looks at the rat in every camera that sees it, in every frame;
  * the 12 pictures are put together to the corrected maze picture (video);
  * the cut-outs the keypoint model saw are kept as a small video (one picture per row of the
    table), so another keypoint model can be used later without the 12 videos (new_keypoints).

Nothing is decided here. What each camera saw goes into <session>_camera_views.npz;
camera_fusion.py makes one rat, one head direction and the researchers from it, in seconds, and
can be repeated without the videos.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess as sp
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_SRC = Path(__file__).resolve().parent.parent
for _p in (str(_SRC / "tracker"), str(_SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from camera_clock import save_npz
from keypoints import KeypointModel, cut_window
from maze_geometry import PICTURE, MazeGeometry

BLOCK = 32                 # session frames handled together
DETECT_EVERY = 2           # the detector looks at every second frame of all 12 cameras (15 x per second)
MIN_CONF = {1: .20, 2: .30}      # kept in the file; the decision (0.55) is made in camera_fusion
RAT, RESEARCHER = 1, 2
MAX_RATS = 2               # finds per picture that get keypoints (a mirror image can be the first one)
OFF_PATH_CM = 25           # no keypoints for a find this far from the path (rest box, table)
SMALL = (480, 640)         # detector input: the 600 x 800 picture at 0.8


# ------------------------------------------------------------------------------- reading
class EyeReader:
    """Reads the eye videos side by side, each in its own thread, always forward."""

    def __init__(self, videos, frame_index, detect_every=DETECT_EVERY, block=BLOCK, ahead=2):
        self.videos, self.index = videos, frame_index
        self.every, self.block, self.ahead = detect_every, block, ahead
        self.n = min(len(v) for v in frame_index.values())
        self.pool = {q: ThreadPoolExecutor(1) for q in videos}
        self.cap = {q: cv2.VideoCapture(str(p), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2]) for q, p in videos.items()}
        self.at = {q: 0 for q in videos}                  # next frame the decoder will give
        self.last = {q: (-1, None) for q in videos}

    def _picture(self, q, k):
        if k < 0:
            return None
        if self.last[q][0] == k:                          # cameras drift: now and then one frame serves twice
            return self.last[q][1]
        c = self.cap[q]
        if k < self.at[q] or k - self.at[q] > 400:
            c.set(cv2.CAP_PROP_POS_FRAMES, k // 250 * 250)          # a complete picture every 250 frames
            self.at[q] = k // 250 * 250
        while self.at[q] < k:
            if not c.grab():
                return None
            self.at[q] += 1
        ok, f = c.read()
        self.at[q] += 1
        if not ok:
            return None
        if q >= 7:
            f = cv2.rotate(f, cv2.ROTATE_180)
        self.last[q] = (k, f)
        return f

    def _load(self, q, a, b):
        full, small = [], {}
        for i in range(a, b):
            f = self._picture(q, int(self.index[q][i]))
            full.append(f)
            if f is not None and i % self.every == 0:
                small[i] = cv2.resize(f, SMALL, interpolation=cv2.INTER_LINEAR)[..., ::-1]
        return full, small

    def blocks(self, start=0, stop=None):
        """(a, b, {camera: [picture or None]}, {camera: {frame: small RGB picture}}) one after the other."""
        stop = self.n if stop is None else min(stop, self.n)
        edges = [(a, min(a + self.block, stop)) for a in range(start, stop, self.block)]
        waiting = []
        for e in edges[:self.ahead]:
            waiting.append((e, {q: self.pool[q].submit(self._load, q, *e) for q in self.videos}))
        for j in range(len(edges)):
            (a, b), jobs = waiting.pop(0)
            if j + self.ahead < len(edges):
                e = edges[j + self.ahead]
                waiting.append((e, {q: self.pool[q].submit(self._load, q, *e) for q in self.videos}))
            got = {q: f.result() for q, f in jobs.items()}
            yield a, b, {q: g[0] for q, g in got.items()}, {q: g[1] for q, g in got.items()}

    def close(self):
        for q in self.videos:
            self.pool[q].shutdown(wait=True)
            self.cap[q].release()


# ------------------------------------------------------------------------------- detector
class OutlineDetector:
    """rat_outline_v1.pt without the Python overhead per picture. Same numbers as model.predict
    at imgsz 640."""

    def __init__(self, weights, device="cuda", batch=48):
        import torch
        from ultralytics import YOLO
        self.torch, self.batch = torch, batch
        self.device = device if torch.cuda.is_available() else "cpu"
        net = YOLO(str(weights))
        names = {v: k for k, v in net.names.items()}
        if names.get("rat") != RAT or names.get("researcher") != RESEARCHER:
            raise ValueError(f"{weights}: classes are {net.names}; expected 1 = rat, 2 = researcher")
        self.net = net.model.to(self.device).eval()
        if self.device != "cpu":
            self.net = self.net.half()

    def __call__(self, pictures):
        """pictures: list of 640 x 480 RGB uint8. Returns one list per picture of dicts with
        cls, conf, box (x1, y1, x2, y2), centre (of the outline), area, held (share of a rat's
        outline covered by a researcher), all in pixels of the 600 x 800 picture."""
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(pictures), self.batch):
                x = torch.from_numpy(np.stack(pictures[i:i + self.batch])).to(self.device, non_blocking=True)
                x = x.permute(0, 3, 1, 2)
                x = (x.half() if self.device != "cpu" else x.float()) / 255
                o = self.net(x)[0]
                det, proto = o[0], o[1]
                keep = ((det[..., 5] == RAT) & (det[..., 4] >= MIN_CONF[RAT])) | \
                       ((det[..., 5] == RESEARCHER) & (det[..., 4] >= MIN_CONF[RESEARCHER]))
                b, j = keep.nonzero(as_tuple=True)
                res = [[] for _ in range(len(x))]
                if len(b):
                    d = det[b, j].float()
                    p = proto[b].float()                                          # (n, 32, 160, 120)
                    m = torch.einsum("nc,nchw->nhw", d[:, 6:], p) > 0
                    h, w = m.shape[1:]
                    ys = torch.arange(h, device=m.device)[None, :, None] * 4 + 1.5
                    xs = torch.arange(w, device=m.device)[None, None] * 4 + 1.5
                    m &= (xs >= d[:, 0, None, None] - 2) & (xs <= d[:, 2, None, None] + 2) & \
                         (ys >= d[:, 1, None, None] - 2) & (ys <= d[:, 3, None, None] + 2)
                    area = m.sum((1, 2)).float()
                    cx = (m * xs).sum((1, 2)) / area.clamp(min=1)
                    cy = (m * ys).sum((1, 2)) / area.clamp(min=1)
                    held = torch.zeros(len(d), device=m.device)
                    for k in (d[:, 5] == RAT).nonzero()[:, 0].tolist():
                        r = (b == b[k]) & (d[:, 5] == RESEARCHER)
                        if r.any():
                            held[k] = (m[k] & m[r].any(0)).sum() / area[k].clamp(min=1)
                    d, area, cx, cy, held = (t.cpu().numpy() for t in (d[:, :6], area, cx, cy, held))
                    for k, pic in enumerate(b.tolist()):
                        box = d[k, :4] / .8
                        c = ((cx[k] + .5) / .8 - .5, (cy[k] + .5) / .8 - .5) if area[k] > 0 else ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
                        res[pic].append(dict(cls=int(d[k, 5]), conf=float(d[k, 4]), box=box, centre=c,
                                             area=float(area[k]) * 25, held=float(held[k])))
                out += res
        return out


def window_centre(d):
    """Where the keypoint model wants the cut-out: as in its training pictures."""
    x1, y1, x2, y2 = d["box"]
    return .4 * d["centre"][0] + .3 * (x1 + x2), .4 * d["centre"][1] + .3 * (y1 + y2)


# ------------------------------------------------------------------------------- video
class PictureWriter:
    """Pictures -> H.264. The corrected maze picture goes to the GPU encoder when there is one;
    `exact` = nearly without loss, on the CPU (for the small cut-outs)."""

    def __init__(self, path, fps, size=PICTURE, bitrate="6000k", exact=False):
        from tools import vcodec
        self.path, self.exact = Path(path), exact
        if exact:
            enc = vcodec.Encoder(vcodec.CPU_VCODEC, ["-preset", "veryfast", "-crf", "10"], [], "")
        else:
            enc = vcodec.select(mode="bitrate", size=size, bitrate=bitrate, verbose=False)
            if enc.filter_chain or enc.global_args:          # an encoder that needs hardware frames
                enc = vcodec.Encoder(vcodec.CPU_VCODEC, ["-preset", "veryfast", "-crf", "20"], [], "")
        cmd = [vcodec.ffmpeg_cmd(), "-y", "-hide_banner", "-loglevel", "error", "-f", "rawvideo",
               "-pix_fmt", "bgr24" if exact else "yuv420p", "-s", f"{size[0]}x{size[1]}", "-r", f"{fps:g}", "-i", "-", "-an",
               "-c:v", enc.codec, *enc.args, "-g", "250", "-pix_fmt", "yuv444p" if exact else "yuv420p", str(self.path)]
        self.p = sp.Popen(cmd, stdin=sp.PIPE)
        self.q = queue.Queue(maxsize=96)
        self.error = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        while (f := self.q.get()) is not None:
            if self.error is None:
                try:
                    self.p.stdin.write((f if self.exact else cv2.cvtColor(f, cv2.COLOR_BGR2YUV_I420)).tobytes())
                except OSError as e:
                    self.error = e

    def write(self, picture):
        if self.error is not None:
            raise RuntimeError(f"writing {self.path} failed: {self.error}")
        self.q.put(picture)

    def close(self):
        self.q.put(None)
        self.t.join()
        self.p.stdin.close()
        if self.p.wait() != 0 or self.error is not None:
            raise RuntimeError(f"ffmpeg could not write {self.path}")


# ------------------------------------------------------------------------------- the pass
def _between(before, after, share):
    """Finds of the two neighbouring detector frames -> places in a frame between them."""
    out, used = [], set()
    for d in before:
        a = np.array(window_centre(d))
        best = min(((np.hypot(*(np.array(window_centre(e)) - a)), k) for k, e in enumerate(after) if k not in used), default=None)
        if best is not None and best[0] < 90:
            used.add(best[1])
            e = after[best[1]]
            out.append((*(a + (np.array(window_centre(e)) - a) * share), min(d["conf"], e["conf"]), max(d["held"], e["held"])))
        else:
            out.append((*a, .8 * d["conf"], d["held"]))
    out += [(*window_centre(e), .8 * e["conf"], e["held"]) for k, e in enumerate(after) if k not in used]
    return out


def track_views(videos, frame_index, out_file, detector, keypoints, geometry=None, video_file=None, cuts_file=None,
                start=0, stop=None, detect_every=DETECT_EVERY, fps=30.0, say=print, threads=6):
    """The pass over the videos. `frame_index`: {camera: frame of that camera for every session
    frame, -1 = none}. Writes `out_file` (and `video_file`, `cuts_file`); returns a dict with
    counts and times."""
    g = geometry or MazeGeometry()
    reader = EyeReader(videos, frame_index, detect_every)
    stop = reader.n if stop is None else min(stop, reader.n)
    maps = g.mosaic_maps() if video_file else None
    writer = PictureWriter(video_file, fps) if video_file else None
    pool = ThreadPoolExecutor(threads)
    side = keypoints.window
    cutter = PictureWriter(cuts_file, fps, (side, side), exact=True) if cuts_file else None
    seen, views = [], []                    # rows of the two tables
    clock = dict(read=0., detect=0., keypoints=0., rest=0.)
    t0 = t = time.time()

    def lap(k):
        nonlocal t
        n = time.time()
        clock[k] += n - t
        t = n

    def finish(a, b, full, found, nxt):
        """Keypoints and picture of one block, once the detector has seen the next one."""
        jobs = []
        for q in full:
            for i in range(a, b):
                f = full[q][i - a]
                if f is None:
                    continue
                i0 = i - i % detect_every
                if i == i0:
                    rats = [(*window_centre(d), d["conf"], d["held"]) for d in found[q].get(i, [])]
                else:
                    i1 = i0 + detect_every
                    after = found[q].get(i1) if i1 < b else nxt.get(q, {}).get(i1)
                    before = found[q].get(i0, [])
                    rats = _between(before, before if after is None else after, (i - i0) / detect_every)
                rats = sorted(rats, key=lambda r: -r[2])[:MAX_RATS]
                if not rats:
                    continue
                path = g.distance_to_path(g.camera_to_maze(q, [r[:2] for r in rats], g.heights["default"]))
                for r, d in zip(rats, path):
                    if d <= OFF_PATH_CM:
                        jobs.append((i, q, r, f))
        jobs.sort(key=lambda j: j[:2])                       # by frame, so the cut-outs can be read forward
        cuts = [cut_window(f, r[0], r[1], side) for _, _, r, f in jobs]
        if cuts:
            xy, p = keypoints([c[0] for c in cuts])
            for (i, q, r, _), (w, x0, y0), k, c in zip(jobs, cuts, xy, p):
                views.append((i, q, int(frame_index[q][i]), r[2], r[3], x0, y0, *(k + [x0, y0]).ravel(), *c))
                if cutter:
                    cutter.write(w)
        lap("keypoints")
        if writer:
            for pic in pool.map(lambda i: g.mosaic({q: full[q][i - a] for q in full}, maps), range(a, b)):
                writer.write(pic)
        lap("rest")

    held = None
    done = start
    last_said = time.time()
    try:
        for a, b, full, small in reader.blocks(start, stop):
            lap("read")
            keys = [(q, i) for q in small for i in small[q]]
            result = detector([small[q][i] for q, i in keys]) if keys else []
            found = {q: {} for q in full}
            for (q, i), ds in zip(keys, result):
                found[q][i] = [d for d in ds if d["cls"] == RAT]
                for d in ds:
                    seen.append((i, q, d["cls"], d["conf"], *d["box"], *d["centre"], d["area"], d["held"]))
            lap("detect")
            if held is not None:
                finish(*held, found)
                done = held[1]
            held = (a, b, full, found)
            if time.time() - last_said > 20:
                last_said = time.time()
                v = (done - start) / max(time.time() - t0, 1e-6)
                say(f"[cameras] {done - start}/{stop - start} frames, {v:.0f} per second, "
                    f"{(stop - done) / max(v, 1e-6) / 60:.0f} min left", flush=True)
        if held is not None:
            finish(*held, {})
    finally:
        reader.close()
        pool.shutdown()
        for w in (writer, cutter):
            if w:
                w.close()
    k = len(keypoints.points)
    S = np.array(seen, np.float32).reshape(-1, 12)
    V = np.array(views, np.float64).reshape(-1, 7 + 3 * k)
    info = dict(start=start, stop=stop, detect_every=detect_every, points=keypoints.points,
                error_at_certainty=keypoints.cfg.get("error_at_certainty"),
                seconds=round(time.time() - t0, 1), clock={a: round(b, 1) for a, b in clock.items()},
                keypoint_model=keypoints.cfg.get("source"), finds=len(S), views=len(V))
    save_npz(out_file, finds=S, view_frame=V[:, 0].astype(np.int32), view_camera=V[:, 1].astype(np.int8),
                        view_eye_frame=V[:, 2].astype(np.int32), view_conf=V[:, 3].astype(np.float32),
                        view_held=V[:, 4].astype(np.float32), view_corner=V[:, 5:7].astype(np.int16),
                        view_xy=V[:, 7:7 + 2 * k].reshape(-1, k, 2).astype(np.float32),
                        view_p=V[:, 7 + 2 * k:].astype(np.float32), info=json.dumps(info))
    return info


def new_picture(videos, frame_index, geometry, video_file, start=0, stop=None, fps=30.0, say=print, threads=6):
    """Only the corrected maze picture again, e.g. with a better calibration. What the detector and
    the keypoint model saw does not depend on it. Minutes, no graphics card."""
    reader = EyeReader(videos, frame_index, DETECT_EVERY)
    stop = reader.n if stop is None else min(stop, reader.n)
    maps, writer, pool = geometry.mosaic_maps(), PictureWriter(video_file, fps), ThreadPoolExecutor(threads)
    t0 = said = time.time()
    try:
        for a, b, full, _ in reader.blocks(start, stop):
            for pic in pool.map(lambda i: geometry.mosaic({q: full[q][i - a] for q in full}, maps), range(a, b)):
                writer.write(pic)
            if time.time() - said > 20:
                said = time.time()
                v = (b - start) / (said - t0)
                say(f"[cameras] maze picture {b - start}/{stop - start}, {v:.0f} per second, {(stop - b) / v / 60:.0f} min left", flush=True)
    finally:
        reader.close()
        pool.shutdown()
        writer.close()


def new_keypoints(views_file, cuts_file, keypoints, say=print, batch=512):
    """Another keypoint model on the kept cut-outs: replaces the points in `views_file`. Minutes
    instead of the whole pass."""
    v = dict(np.load(views_file))
    n = len(v["view_frame"])
    cap = cv2.VideoCapture(str(cuts_file))
    have = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if have != n or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) != keypoints.window:
        raise RuntimeError(f"{cuts_file} has {have} pictures for {n} views: the videos must be looked at again")
    XY, P = [], []
    for a in range(0, n, batch):
        w = [cap.read()[1] for _ in range(min(batch, n - a))]
        xy, p = keypoints(w)
        XY.append(xy + v["view_corner"][a:a + len(w)][:, None])
        P.append(p)
        if a // batch % 40 == 0:
            say(f"[keypoints] {a}/{n}", flush=True)
    info = json.loads(str(v["info"]))
    info.update(points=keypoints.points, keypoint_model=keypoints.cfg.get("source"), error_at_certainty=keypoints.cfg.get("error_at_certainty"))
    v.update(view_xy=np.concatenate(XY).astype(np.float32), view_p=np.concatenate(P).astype(np.float32), info=json.dumps(info))
    save_npz(views_file, **v)
