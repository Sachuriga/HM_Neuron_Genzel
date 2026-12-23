"""The later steps use the scale and the nodes of the session they look at."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "src" / "tracker", ROOT / "src" / "nwb"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import plot_trials as PT
import visualize_nwb as V
from maze_geometry import MazeGeometry
from tools import session_geometry


@pytest.fixture
def ops(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    g = MazeGeometry()
    (new / "20260306_Rat1_tracking_geometry.json").write_text(json.dumps(dict(
        track_mode="cameras", px_per_m=100 * g.px_per_cm, nodes_px={n: list(p) for n, p in g.node_pixels().items()})))
    yield old, new
    V.use_session(None)                     # the values other tests expect
    PT.use_session(None)


def corridor(nodes):
    """Median length of the corridors inside the hexagon fields, in m."""
    g = MazeGeometry()
    return np.median([np.hypot(*np.subtract(nodes[int(a)], nodes[int(b)])) for a, b in g.edges if a[0] == b[0]])


def test_views_of_the_nwb(ops):
    old, new = ops
    V.find_nwb_file(old)
    assert (V.SCALE_X, V.SCALE_Y) == (1176 / 9, 712 / 5) and V.MAZE_EXTENT == (0., 9., 0., 5.)
    nodes = V.load_nodes()
    raw = pd.read_csv(session_geometry.NODE_LIST, header=None, names=["id", "x", "y"]).set_index("id")
    assert nodes[205] == (raw.x[205] / V.SCALE_X, raw.y[205] / V.SCALE_Y)
    assert corridor(nodes) != pytest.approx(.363, abs=.01)        # the old picture is not to scale
    V.find_nwb_file(new)
    assert V.SCALE_X == V.SCALE_Y and corridor(V.load_nodes()) == pytest.approx(.363, abs=.004)      # whole pixels
    assert V.MAZE_EXTENT[1] == pytest.approx(1176 / V.SCALE_X)
    V.find_nwb_file(old)                                          # and back: nothing stays behind
    assert V.SCALE_X == 1176 / 9 and V.load_nodes()[205] == nodes[205]


def test_plots(ops):
    old, new = ops
    assert PT.use_session(old) == (1176 / 9, 712 / 5) and PT.SEAM_X
    assert PT.use_session(new)[0] == PT.use_session(new)[1] and PT.SEAM_X == PT.SEAM_Y == []
    x = np.r_[np.linspace(1., 1.4, 20), np.linspace(1.6, 2., 20)]
    fixed, _, n = PT.repair_stitch_jumps(x, np.full(40, 2.))[:3]
    assert np.allclose(fixed, x)                                  # no seams, nothing to repair
    PT.use_session(old)
    assert PT.SEAM_X == pytest.approx([1.5, 3., 4.5, 6., 7.5]) and PT.SEAM_Y == [2.5]


def test_neighbours_are_the_same_in_both_pictures(ops):
    old, new = ops
    a, b = (PT.build_hexmaze_graph(session_geometry.node_table(o)) for o in (old, new))
    assert set(a.nodes) == set(b.nodes)
    e = lambda G: {tuple(sorted(x)) for x in G.edges}
    assert e(a) == e(b) and len(e(a)) == 125


def test_the_cameras_are_the_default_only_with_videos_and_models(tmp_path, monkeypatch):
    from tools import session_geometry as G
    for n in ("TRACK_MODE", "RAT_OUTLINE_PATH", "KEYPOINT_MODEL_PATH"):
        monkeypatch.delenv(n, raising=False)
    [(tmp_path / f"eye{q:02d}_x.mp4").write_bytes(b"") for q in range(1, 13)]
    assert G.track_mode(tmp_path) == "stitched"                 # no models set: as before
    monkeypatch.setenv("RAT_OUTLINE_PATH", str(tmp_path / "eye01_x.mp4"))
    monkeypatch.setenv("KEYPOINT_MODEL_PATH", str(tmp_path))
    assert G.track_mode(tmp_path) == "cameras"
    (tmp_path / "eye12_x.mp4").unlink()
    assert G.track_mode(tmp_path) == "stitched"                 # a camera is missing
    monkeypatch.setenv("TRACK_MODE", "Cameras")
    assert G.track_mode(tmp_path) == "cameras"
