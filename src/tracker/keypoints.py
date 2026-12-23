"""Rat keypoints on cut-outs of single camera pictures (step 4, TRACK_MODE = cameras).

The model is a folder made by src/dlc/export_keypoint_model.py: one or more network files
(.pt2) and keypoints.json. DeepLabCut itself is not needed here. A better model later is only another
folder in KEYPOINT_MODEL_PATH.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

_SRC = Path(__file__).resolve().parent.parent
for _p in (str(_SRC), str(_SRC / "dlc")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _normalize():
    # the same function step d uses; the models were trained on pictures treated by it
    from dlc.tracking_eyes import normalize_brightness
    return normalize_brightness


def cut_window(picture, cx, cy, side):
    """Square of `side` camera pixels centred on (cx, cy), black outside the picture.
    Returns the cut-out and its top-left corner."""
    side = int(side)
    x0, y0 = int(round(cx)) - side // 2, int(round(cy)) - side // 2
    h, w = picture.shape[:2]
    out = np.zeros((side, side, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + side, w), min(y0 + side, h)
    if xb > xa and yb > ya:
        out[ya - y0:yb - y0, xa - x0:xb - x0] = picture[ya:yb, xa:xb]
    return out, x0, y0


class KeypointModel:
    def __init__(self, folder, device="cuda", half=True, max_models=None, threads=4):
        import torch
        self.torch = torch
        folder = Path(folder)
        self.cfg = json.loads((folder / "keypoints.json").read_text(encoding="utf-8"))
        self.points, self.size, self.window = self.cfg["points"], int(self.cfg["size"]), int(self.cfg["window"])
        self.device = device if torch.cuda.is_available() else "cpu"
        self.half = half and self.device != "cpu"
        self.nets = []
        for f in self.cfg["files"][:max_models or self.cfg.get("votes") or 1]:      # the model folder says how many vote
            ep = torch.export.load(str(folder / f))
            if self.device != "cpu":
                from torch.export.passes import move_to_device_pass
                ep = move_to_device_pass(ep, self.device)
            self.nets.append(ep.module())
        self.normalize = _normalize() if self.cfg.get("normalize_brightness", True) else (lambda x: x)
        self.pool = ThreadPoolExecutor(threads)

    def _prepare(self, window):
        w = self.normalize(window)
        return cv2.resize(w, (self.size, self.size), interpolation=cv2.INTER_LANCZOS4)[..., ::-1]

    def __call__(self, windows, batch=64):
        """windows: list of (window, window, 3) BGR uint8 cut-outs, not yet brightness-adjusted.
        Returns points (n, k, 2) in cut-out pixels and certainty (n, k). Several models vote with
        a certainty-weighted median, so one that swaps head and tail does not pull a point away."""
        torch = self.torch
        k = len(self.points)
        if not len(windows):
            return np.empty((0, k, 2)), np.empty((0, k))
        x = np.stack(list(self.pool.map(self._prepare, windows)))
        xy, pr = [], []
        with torch.no_grad(), torch.autocast(self.device if self.device == "cpu" else "cuda", dtype=torch.float16, enabled=self.half):
            for net in self.nets:
                a, b = [], []
                for i in range(0, len(x), batch):
                    t = torch.from_numpy(x[i:i + batch].copy()).to(self.device).permute(0, 3, 1, 2)
                    t = t.float() / 255
                    u, v = net(t)
                    a.append(u.float().cpu().numpy())
                    b.append(v.float().cpu().numpy())
                xy.append(np.concatenate(a))
                pr.append(np.concatenate(b))
        xy, pr = np.stack(xy), np.stack(pr)
        xy = (xy + .5) * self.window / self.size - .5
        if len(self.nets) == 1:
            return xy[0], pr[0]
        out = np.empty(xy.shape[1:])
        for c in range(2):
            o = np.argsort(xy[..., c], axis=0)
            s = np.take_along_axis(xy[..., c], o, 0)
            w = np.cumsum(np.take_along_axis(pr, o, 0) + 1e-6, 0)
            j = (w < w[-1:] / 2).sum(0)
            out[..., c] = np.take_along_axis(s, j[None], 0)[0]
        return out, pr.mean(0)
