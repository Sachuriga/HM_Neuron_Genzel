"""How large is the error of a keypoint at a given certainty? Run once for every new keypoint model.

    python measure_keypoint_certainty.py <model folder> <labels.csv> "<frames>/f{n:02d}.png" [more pairs ...]

With as many networks as step 4 will use (KEYPOINT_MODELS, default 1): together they are more certain.

Uses only the frames of the splits val and test, which the networks did not train on. Writes
"error_at_certainty" (certainties, expected errors in cm) into <model folder>/keypoints.json;
camera_fusion.py weighs the cameras with it. Without it the values measured for rat13_v2 count.
"""
import csv
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tracker"))
CM_PER_PX = 35.5 / 106           # at the height of the back, camera 227 cm above the maze
AT = (.2, .35, .45, .55, .65, .75, .85, .95)


def table(error, certainty, at=AT, enough=25):
    """Expected error (two thirds of the 85 % quantile) around each certainty, never falling with less certainty."""
    ok = np.isfinite(error)
    error, certainty = error[ok], certainty[ok]
    p, e = [], []
    for a in at:
        near = np.argsort(np.abs(certainty - a))[:max(enough, int((np.abs(certainty - a) < .05).sum()))]
        if len(near) >= enough and np.abs(certainty[near] - a).max() < .12:
            p.append(a)
            e.append(float(np.quantile(error[near], .85) / 1.5))
    e = list(np.maximum.accumulate(e[::-1])[::-1])
    p, e = [0., *p, 1.], [max(20., 2 * e[0]), *e, .8 * e[-1]]
    return [round(x, 3) for x in p], [round(x, 2) for x in e]


def main(folder, pairs):
    from keypoints import KeypointModel
    m = KeypointModel(folder, max_models=int(os.environ.get("KEYPOINT_MODELS", "").strip() or 0) or None)
    E, P = [], []
    for labels, frames in pairs:
        rows = [r for r in csv.DictReader(open(labels, encoding="utf-8-sig")) if r.get("split") in ("val", "test")]
        rows = [(r, frames.format(n=int(r["n"]))) for r in rows]
        rows = [(r, f) for r, f in rows if Path(f).exists()]
        if not rows:
            continue
        want = np.array([[[float(r[k + c]) if r[k + c] else np.nan for c in ("_x", "_y")] for k in m.points] for r, _ in rows])
        got, p = m([cv2.imread(f) for _, f in rows])
        E.append(np.linalg.norm(got - want, axis=2).ravel() * CM_PER_PX)
        P.append(p.ravel())
        print(f"{labels}: {len(rows)} frames, error median {np.nanmedian(E[-1]):.2f} cm, 90 % {np.nanpercentile(E[-1], 90):.2f} cm")
    t = table(np.concatenate(E), np.concatenate(P))
    f = Path(folder) / "keypoints.json"
    cfg = json.loads(f.read_text(encoding="utf-8"))
    cfg["error_at_certainty"] = t
    f.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print("certainty   ", *t[0], "\nexpected cm ", *t[1])


if __name__ == "__main__":
    if len(sys.argv) < 4 or len(sys.argv) % 2:
        raise SystemExit(__doc__)
    main(sys.argv[1], list(zip(sys.argv[2::2], sys.argv[3::2])))
