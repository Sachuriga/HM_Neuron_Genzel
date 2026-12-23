"""Scale and node positions of one session's tracking picture.

Sessions tracked on the 12 separate cameras (TRACK_MODE = cameras) bring their own file,
<session>_tracking_geometry.json: one true scale for x and y and the nodes where they really are.
Sessions tracked in the stitched picture have no such file and keep what the later steps always
used: src/tools/node_list_new.csv and a picture of 9 x 5 m."""
import json
from pathlib import Path

import pandas as pd

PICTURE = (1176, 712)
STITCHED_M = (9.0, 5.0)
NODE_LIST = Path(__file__).resolve().parent / "node_list_new.csv"


def read(op_folder):
    """The session's own geometry (dict), or None for a session tracked in the stitched picture."""
    if op_folder is None or not Path(op_folder).is_dir():
        return None
    hits = [p for p in sorted(Path(op_folder).glob("*_tracking_geometry.json")) if not p.name.startswith("._")]
    return json.loads(hits[0].read_text(encoding="utf-8")) if hits else None


def scale(op_folder):
    """(pixels per metre in x, in y, width of the picture in m, height in m)."""
    g = read(op_folder)
    if g is None:
        return PICTURE[0] / STITCHED_M[0], PICTURE[1] / STITCHED_M[1], *STITCHED_M
    s = float(g["px_per_m"])
    return s, s, PICTURE[0] / s, PICTURE[1] / s


def node_table(op_folder=None):
    """DataFrame id, x, y (pixels of the tracking picture) of all nodes."""
    g = read(op_folder)
    if g is None:
        return pd.read_csv(NODE_LIST, header=None, names=["id", "x", "y"])
    return pd.DataFrame([(int(n), x, y) for n, (x, y) in g["nodes_px"].items()], columns=["id", "x", "y"])


def track_mode(ip):
    """How step 4 tracks the session in folder `ip`: TRACK_MODE when it is set. Else "cameras" (the 12 eye
    videos, outline detector + keypoints) when the videos are there and both models are set in
    hm_tracker_paths.txt, and "stitched" when not."""
    import os
    m = os.environ.get("TRACK_MODE", "").strip().lower()
    if m:
        return m
    here = lambda name: os.path.exists(os.environ.get(name, "").strip() or "?")
    videos = len(list(Path(ip).glob("eye??_*.mp4"))) >= 12
    return "cameras" if videos and here("RAT_OUTLINE_PATH") and here("KEYPOINT_MODEL_PATH") else "stitched"
