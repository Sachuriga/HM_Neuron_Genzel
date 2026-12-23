"""From a pixel in one of the 12 eye cameras to a place in the real hexmaze, and back (step 4,
TRACK_MODE = cameras).

The calibration file (src/tools/maze_calibration_2026.json) holds one pinhole model per camera
and the maze itself, in centimetres. It was fitted on the line where the path floor meets the
walls (height 0) and on the white wall caps (at their own height); see its "made_from" entry.

Axes: x to the right, y down, as in the stitched picture; z = height above the path floor.
Camera pictures: 600 x 800, bottom-row cameras (7-12) rotated by 180 degrees, as everywhere here.

A point above the floor looks further out than it is: 6 cm above the floor, 1 m away from the
spot below the camera, gives an error of almost 3 cm. So every projection needs the height of
the point; the mean heights of the rat's body points are in the calibration file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

CALIBRATION = Path(__file__).resolve().parent.parent / "tools" / "maze_calibration_2026.json"
PICTURE = (1176, 712)             # the tracking picture: same size as before
PICTURE_W, PICTURE_H = PICTURE


class MazeGeometry:
    def __init__(self, path=CALIBRATION):
        c = json.loads(Path(path).read_text(encoding="utf-8"))
        self.data = c
        self.f, self.k1, self.k2 = c["focal_px"], c["lens_k1"], c["lens_k2"]
        self.centre = np.array(c["principal_point"], float)
        self.cams = {int(q): np.array([*v["rotation"], v["x"], v["y"], v["z"]], float) for q, v in c["cameras"].items()}
        self.R = {q: cv2.Rodrigues(v[:3])[0] for q, v in self.cams.items()}
        self.nodes = {n: np.array(xy, float) for n, xy in c["nodes_cm"].items()}
        self.edges = [(a, b) for a, b in c["corridors"]]
        self.heights = c["heights_cm"]
        self.path_width = c["path_width_cm"]
        # the tracking picture: the whole maze, centred, one scale for x and y
        self.px_per_cm = c["picture_px_per_cm"]
        xy = np.array([v for n, v in self.nodes.items() if n[0] != "5"])
        self.origin = np.array(PICTURE, float) / 2 - (xy.min(0) + xy.max(0)) / 2 * self.px_per_cm

    def fingerprint(self):
        """Changes when the corrected maze picture would look different."""
        c = self.data
        what = [c[k] for k in ("focal_px", "lens_k1", "lens_k2", "principal_point", "cameras", "nodes_cm", "picture_px_per_cm")]
        return hashlib.md5(json.dumps([what, self.heights["picture"]], sort_keys=True).encode()).hexdigest()[:12]

    # ------------------------------------------------------------ camera <-> maze (cm)
    def _undistort(self, d):
        """Picture radius -> radius without the lens error (Newton; exact to 1e-9)."""
        r_d = np.hypot(d[..., 0], d[..., 1])
        r = r_d.copy()
        for _ in range(8):
            r2 = r * r
            r = r - (r * (1 + self.k1 * r2 + self.k2 * r2 * r2) - r_d) / (1 + 3 * self.k1 * r2 + 5 * self.k2 * r2 * r2)
        return d * (r / np.maximum(r_d, 1e-12))[..., None]

    def camera_to_maze(self, camera, uv, height=0.):
        """Pixels (n, 2) of `camera` -> x, y in the maze (cm) of points `height` cm above the floor."""
        uv = np.atleast_2d(np.asarray(uv, float))
        d = self._undistort((uv - self.centre) / self.f)
        ray = np.concatenate([d, np.ones((len(d), 1))], 1) @ self.R[camera]
        c = self.cams[camera]
        s = (c[5] - np.asarray(height, float)) / ray[:, 2]
        return ray[:, :2] * np.reshape(s, (-1, 1)) + c[3:5]

    def maze_to_camera(self, camera, xy, height=0.):
        """x, y in the maze (cm) at `height` -> pixels of `camera`. NaN where the camera cannot look."""
        xy = np.atleast_2d(np.asarray(xy, float))
        c = self.cams[camera]
        p = np.column_stack([xy, np.broadcast_to(-np.asarray(height, float), (len(xy),))])
        q = (p - [c[3], c[4], -c[5]]) @ self.R[camera].T
        d = q[:, :2] / q[:, 2:]
        r2 = (d ** 2).sum(1)
        uv = d * (1 + self.k1 * r2 + self.k2 * r2 * r2)[:, None] * self.f + self.centre
        uv[(q[:, 2] <= 0) | (r2 > .81)] = np.nan       # beyond the picture the lens formula folds back
        return uv

    def off_axis(self, camera, xy):
        """Distance (cm) in the maze from the spot below the camera: small = seen from above."""
        return np.hypot(*(np.atleast_2d(xy) - self.cams[camera][3:5]).T)

    # ------------------------------------------------------------ maze <-> tracking picture
    def to_picture(self, xy):
        return np.asarray(xy, float) * self.px_per_cm + self.origin

    def from_picture(self, px):
        return (np.asarray(px, float) - self.origin) / self.px_per_cm

    def node_pixels(self):
        """{node: (x, y)} in the tracking picture, whole pixels: what the trial rules use."""
        return {n: tuple(int(round(v)) for v in self.to_picture(xy)) for n, xy in self.nodes.items()}

    def lengths_m(self):
        """{(node, node): metres} of all corridors and bridges, both directions."""
        o = {}
        for a, b in self.edges:
            d = float(np.linalg.norm(self.nodes[a] - self.nodes[b])) / 100
            o[a, b] = o[b, a] = d
        return o

    def distance_to_path(self, xy):
        """Distance (cm) of points to the middle line of the nearest corridor."""
        xy = np.atleast_2d(np.asarray(xy, float))
        a = np.array([self.nodes[e[0]] for e in self.edges])
        d = np.array([self.nodes[e[1]] for e in self.edges]) - a
        t = np.clip(((xy[:, None] - a) * d).sum(2) / (d ** 2).sum(1), 0, 1)
        return np.linalg.norm(xy[:, None] - a - t[..., None] * d, axis=2).min(1)

    # ------------------------------------------------------------ the corrected picture
    def mosaic_maps(self, height=None):
        """For every pixel of the tracking picture: which camera shows it (the one that hangs
        nearest) and where in its picture. {camera: (x0, y0, map_x, map_y, mask)}. `height` is the
        plane that fits exactly at the borders between cameras; default: the back of the rat, so
        that the rat is not torn there."""
        z = self.heights["picture"] if height is None else height
        gx, gy = np.meshgrid(np.arange(PICTURE_W, dtype=float), np.arange(PICTURE_H, dtype=float))
        xy = self.from_picture(np.stack([gx.ravel(), gy.ravel()], 1))
        best = np.full(len(xy), np.inf)
        cam = np.zeros(len(xy), int)
        uv = np.full((len(xy), 2), -1.)
        for q in sorted(self.cams):
            u = self.maze_to_camera(q, xy, z)
            top, bottom = (62, 798) if q <= 6 else (1, 737)          # without the time stamps
            ok = (u[:, 0] > 1) & (u[:, 0] < 598) & (u[:, 1] > top) & (u[:, 1] < bottom)
            d = np.where(ok, self.off_axis(q, xy), np.inf)
            m = d < best
            best[m], cam[m], uv[m] = d[m], q, u[m]
        cam = cam.reshape(PICTURE_H, PICTURE_W)
        uv = uv.reshape(PICTURE_H, PICTURE_W, 2).astype(np.float32)
        out = {}
        for q in sorted(self.cams):
            ys, xs = np.nonzero(cam == q)
            if len(ys):
                s = np.s_[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
                out[q] = (xs.min(), ys.min(), uv[s][..., 0].copy(), uv[s][..., 1].copy(),
                          (cam[s] == q).astype(np.uint8))
        return out

    @staticmethod
    def mosaic(frames, maps):
        """{camera: picture} -> the corrected tracking picture."""
        out = np.zeros((PICTURE_H, PICTURE_W, 3), np.uint8)
        for q, (x0, y0, mx, my, mask) in maps.items():
            f = frames.get(q)
            if f is None:
                continue
            p = cv2.remap(f, mx, my, cv2.INTER_LINEAR)
            cv2.copyTo(p, mask, out[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]])
        return out
