"""TRACK_MODE = cameras: clock, projection, merging. No videos, no graphics card needed."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src" / "tracker", ROOT / "src"):
    sys.path.insert(0, str(p))

import camera_clock as K
import camera_fusion as CF
from maze_geometry import PICTURE, MazeGeometry

POINTS = ("snout leftear rightear midbrain neck leftshoulder rightshoulder upperback midbody "
          "lefthip righthip lowerback tailbase").split()
# a straight rat that looks to the right, neck at 0 (cm; y down)
SHAPE = np.array([[6.5, 0], [2.4, -2.5], [2.4, 2.5], [2.6, 0], [0, 0], [-1.5, -2.9], [-1.5, 2.9], [-3.3, 0], [-6.6, 0],
                  [-9, -2.9], [-9, 2.9], [-9.9, 0], [-13.3, 0]], float)


@pytest.fixture(scope="module")
def g():
    return MazeGeometry()


# ---------------------------------------------------------------- geometry
def test_there_and_back(g):
    rng = np.random.default_rng(0)
    for q in g.cams:
        uv = rng.uniform([5, 5], [595, 795], (200, 2))
        h = rng.uniform(0, 40, 200)
        assert np.nanmax(np.abs(g.maze_to_camera(q, g.camera_to_maze(q, uv, h), h) - uv)) < 1e-6


def test_maze_has_its_real_size(g):
    d = {tuple(sorted(e)): np.linalg.norm(g.nodes[e[0]] - g.nodes[e[1]]) for e in g.edges}
    inside = [v for (a, b), v in d.items() if a[0] == b[0]]
    assert len(inside) == 4 * 30 and np.allclose(inside, 36.3, atol=.01)
    across = np.linalg.norm(g.nodes["308"] - g.nodes["310"])            # across one hexagon, middle to middle
    assert abs(across - 10.5 - 51.5) < 2                                 # measured in the maze: 51.5 cm open, path 10.5 cm
    assert len(d) == 125


def test_nodes_lie_in_the_picture_and_do_not_touch(g):
    P = np.array([p for n, p in g.node_pixels().items() if n[0] != "5"])
    assert (P > 20).all() and (P < np.array(PICTURE) - 20).all()
    D = np.linalg.norm(P[:, None] - P[None], axis=2) + 1e9 * np.eye(len(P))
    assert D.min() > 2 * 26 - 1          # the widest node radius of the trial rules is 26 px


def test_every_node_is_seen_near_the_middle_by_a_camera(g):
    maps = g.mosaic_maps()
    assert set(maps) == set(range(1, 13))
    for n, (x, y) in g.node_pixels().items():
        hit = [q for q, (x0, y0, _, _, m) in maps.items() if 0 <= y - y0 < m.shape[0] and 0 <= x - x0 < m.shape[1] and m[y - y0, x - x0]]
        assert len(hit) == 1, n


def test_distance_to_path(g):
    a, b = g.nodes["302"], g.nodes["121"]
    m = (a + b) / 2
    assert g.distance_to_path([m, m + [0, 20]]) == pytest.approx([0, 20], abs=.1)


# ---------------------------------------------------------------- clock
def _led(t, period, start, bright, exposure=.030):
    """Brightness of a blinking LED in pictures taken at t (middle of the exposure)."""
    s = t[:, None] + np.linspace(-.5, .5, 31) * exposure
    return bright * (((s - start) % period) < period / 2).mean(1)


def test_led_pulse_middle_is_exact():
    t = np.arange(0, 60, 1 / 30.006)
    m = K.led_from_trace(60 + _led(t, 2.0036, .137, 140.), t, 2.0036)
    err = (m - (.137 + .5009)) / 2.0036
    assert len(m) > 25 and np.abs((err - np.round(err)) * 2.0036).max() < .004


def test_two_leds_on_one_spot_are_separated():
    t = np.arange(0, 90, 1 / 30.006)
    w = np.repeat((60 + _led(t, 2.0036, .4, 90.) + _led(t, .4028, .05, 70.))[:, None], 3, 1)
    r = K.led_from_trace(K._only(w, "red")[:, 0], t, 2.0036)
    b = K.led_from_trace(K._only(w, "blue")[:, 0], t, .4028)
    e = lambda m, p, o: np.median(np.abs(((m - o) / p - np.round((m - o) / p)) * p))
    assert e(r, 2.0036, .4 + .5009) < .012 and e(b, .4028, .05 + .1007) < .006


def _clock(offsets, n=3000):
    return K.SessionClock({q: np.arange(n) / 30.006 + o for q, o in offsets.items()}, 3.96e-5)


def test_frame_at_picks_the_nearest_picture_in_time():
    c = _clock({3: .045, 8: -.020})
    t = np.arange(100, 200) / 30.006
    assert (c.frame_at(3, t) - np.arange(100, 200) == -1).all()
    assert (c.frame_at(8, t) - np.arange(100, 200) == 1).all()
    assert c.frame_at(3, [-5.])[0] == -1


def test_exposure_runs_from_left_to_right_in_the_raw_picture():
    c = _clock({3: 0., 8: 0.})
    assert c.seconds(3, 10, 599) > c.seconds(3, 10, 0)
    assert c.seconds(8, 10, 599) < c.seconds(8, 10, 0)          # bottom row: pictures are turned by 180 degrees


# ---------------------------------------------------------------- merging
def _views(g, clock, path, heading, cams, time, conf=.9, noise=0., swap=(), held=0., drop=()):
    """What the cameras would see of a rat that walks along `path` (function of time, cm)."""
    rng = np.random.default_rng(1)
    h = np.array([g.heights[n] for n in POINTS])
    rows = {k: [] for k in ("frame", "camera", "eye", "conf", "held", "xy", "p")}
    for q in cams:
        f = clock.frame_at(q, time)
        for i, k in enumerate(f):
            if k < 0 or (q, i) in drop:
                continue
            # every point at the moment this camera exposed its column
            t = np.full(len(POINTS), clock.cams[q][k])
            for _ in range(3):
                a = np.radians([heading(x) for x in t])
                R = np.stack([np.stack([np.cos(a), np.sin(a)], 1), np.stack([-np.sin(a), np.cos(a)], 1)], 1)       # y down, angles counter-clockwise
                xy = np.array([path(x) for x in t]) + np.stack([SHAPE[:, 0] * R[:, 0, 0] + SHAPE[:, 1] * R[:, 0, 1],
                                                                SHAPE[:, 0] * R[:, 1, 0] + SHAPE[:, 1] * R[:, 1, 1]], 1)
                uv = g.maze_to_camera(q, xy, h)
                t = clock.seconds(q, k, uv[:, 0])
            if (i, q) in swap:
                uv = uv[::-1]
            for key, v in zip(rows, (i, q, k, conf, held, uv + rng.normal(0, noise, uv.shape), np.full(len(POINTS), .9))):
                rows[key].append(v)
    return dict(view_frame=np.array(rows["frame"]), view_camera=np.array(rows["camera"]), view_eye_frame=np.array(rows["eye"]),
                view_conf=np.array(rows["conf"], float), view_held=np.array(rows["held"], float), view_xy=np.array(rows["xy"]),
                view_p=np.array(rows["p"]), finds=np.zeros((0, 12)), info=json.dumps(dict(points=POINTS, detect_every=2)))


@pytest.fixture(scope="module")
def run(g):
    """A rat on the bridge 302-121, seen by cameras 3 and 4, that run 75 ms apart."""
    clock = _clock({3: .040, 4: -.035}, 300)
    time = np.arange(5, 95) / 30.006
    return clock, time, (lambda t: g.nodes["302"] + [5 + 12 * t, .1 * t])


def test_running_rat_has_one_smooth_neck(g, run):
    clock, time, path = run
    fast = lambda t: g.nodes["302"] + [20 + 45 * t, .3 * t]
    o = CF.fuse(_views(g, clock, fast, lambda t: 0., (3, 4), time), clock, time, g, say=None)
    want = np.array([fast(t) for t in time])                           # 45 cm/s: 75 ms between the cameras = 3.4 cm
    e = np.linalg.norm(o.neck - want, axis=1)[2:-2]
    assert o.found[2:-2].all() and np.nanmax(e) < .15
    assert (o.n_cams[2:-2] == 2).mean() > .3
    d = np.abs((o.head_deg[2:-2] + 180) % 360 - 180)
    assert np.nanmax(d) < 2


@pytest.mark.parametrize("deg", [0, 37, 90, 180, 251, 300])
def test_head_direction_counts_counter_clockwise_from_the_right(g, run, deg):
    clock, time, path = run
    o = CF.fuse(_views(g, clock, lambda t: path(1), lambda t: deg, (3, 4), time), clock, time, g, say=None)
    assert np.nanmax(np.abs((o.head_deg - deg + 180) % 360 - 180)) < 1.5


def test_one_camera_that_swaps_head_and_tail_is_outvoted(g, run):
    clock, time, path = run
    swap = {(i, 4) for i in range(30, 60)}
    o = CF.fuse(_views(g, clock, lambda t: path(1), lambda t: 0., (3, 4), time, swap=swap), clock, time, g, say=None)
    assert np.nanmax(np.linalg.norm(o.neck - path(1), axis=1)) < 1.
    assert np.nanmax(np.abs((o.head_deg + 180) % 360 - 180)) < 5


def test_short_gaps_are_filled_and_marked_long_ones_stay_empty(g, run):
    clock, time, path = run
    drop = {(q, i) for q in (3, 4) for i in [*range(20, 27), *range(40, 60)]}
    o = CF.fuse(_views(g, clock, path, lambda t: 0., (3, 4), time, drop=drop), clock, time, g, say=None)
    assert (o.neck_from[20:27] == CF.FILLED).all() and np.isfinite(o.neck[20:27]).all()
    assert np.abs(o.neck[20:27] - np.array([path(t) for t in time[20:27]])).max() < .3
    assert (o.neck_from[42:58] == CF.NONE).all() and np.isnan(o.neck[42:58]).all()


def test_the_shown_camera_does_not_flip_at_a_seam(g, run):
    """Two cameras see the rat about equally well and the better one alternates with every picture: the
    video stays with one. It changes once when first one, then the other sees it badly."""
    clock, time, path = run
    v = _views(g, clock, path, lambda t: 0., (3, 4), time)
    odd = (v["view_frame"] % 2 == 1) == (v["view_camera"] == 3)
    v["view_conf"], v["view_p"] = np.where(odd, .95, .8), v["view_p"] - np.where(odd, 0., .06)[:, None]
    changes = lambda o: int((np.diff(o.main_cam[o.found]) != 0).sum())
    shown = lambda o: v["view_camera"][o.best_view[o.found]]
    o = CF.fuse(v, clock, time, g, say=None)
    assert changes(o) == 0 and (shown(o) == o.main_cam[o.found]).all()
    bad = (v["view_frame"] >= 45) == (v["view_camera"] == 3)
    v["view_p"] = np.where(bad[:, None], .68, v["view_p"])
    o = CF.fuse(v, clock, time, g, say=None)
    assert changes(o) == 1 and 40 <= np.flatnonzero(np.diff(o.main_cam))[0] <= 50


def test_unsure_find_needs_a_sure_one_near_by(g, run):
    clock, time, path = run
    lonely = CF.fuse(_views(g, clock, path, lambda t: 0., (3,), time, conf=.4), clock, time, g, say=None)
    assert not lonely.found.any()
    v = _views(g, clock, path, lambda t: 0., (3,), time, conf=.4)
    v["view_conf"][v["view_frame"] % 10 == 0] = .9
    assert CF.fuse(v, clock, time, g, say=None).found.mean() > .9


def test_rat_in_the_hand_is_marked(g, run):
    clock, time, path = run
    o = CF.fuse(_views(g, clock, path, lambda t: 0., (3, 4), time, held=.4), clock, time, g, say=None)
    assert o.held[o.found].all()


def test_a_find_off_the_path_is_not_the_rat(g, run):
    clock, time, _ = run
    beside = (g.nodes["302"] + g.nodes["121"]) / 2 + [-40, 45]
    o = CF.fuse(_views(g, clock, lambda t: beside, lambda t: 0., (4,), time), clock, time, g, say=None)
    assert not o.found.any()


def _stand_up(g, clock, time, at, cams, height, **more):
    """A rat that stands up between 1.0 and 2.2 s: its front `height(t)` cm higher than usual."""
    front = {n: k for n, k in zip(POINTS, (1.15, 1., 1., 1., 1., .8, .8, .7, .45, .1, .1, .1, 0.))}
    v = _views(g, clock, lambda t: at, lambda t: 0., cams, time, **more)
    h = np.array([g.heights[n] for n in POINTS])
    rel = SHAPE.copy()
    for r, (i, q) in enumerate(zip(v["view_frame"], v["view_camera"])):
        up = height(time[i])
        xy = at + rel * [1 - .5 * min(up / 15, 1), 1]                      # from above it looks shorter
        v["view_xy"][r] = g.maze_to_camera(q, xy, h + up * np.array([front[n] for n in POINTS]))
    return v


def test_a_rat_that_stands_up_stays_in_its_place(g, run):
    """Its neck is 20 cm higher for a second. Every camera alone sees it beside its place."""
    clock, time = _clock({1: .040, 7: -.035, 8: .010}, 300), run[1]
    at = np.array([-212., 112.])                              # beside node 401, seen by cameras 1, 7 and 8
    height = lambda t: 15 * np.clip(min(t - 1., 2.2 - t) / .25, 0, 1)
    v = _stand_up(g, clock, time, at, (1, 7, 8), height)
    alone = [CF.fuse({k: (x[v["view_camera"] == q] if k.startswith("view") else x) for k, x in v.items()}, clock, time, g, say=None) for q in (1, 7, 8)]
    apart = max(np.nanmax(np.linalg.norm(a.neck - b.neck, axis=1)) for a in alone for b in alone)
    assert apart > 6                                          # without the height the cameras contradict each other
    assert all(np.isnan(a.neck_height).all() for a in alone)
    o = CF.fuse(v, clock, time, g, say=None)
    want = np.array([height(t) for t in time])
    assert np.nanmax(np.linalg.norm(o.neck - at, axis=1)) < .8
    assert np.nanmax(np.abs(o.neck_height - g.heights["neck"] - want)) < 2.5
    assert (o.n_cams == 3).mean() > .95 and np.nanmax(o.apart) < 1.5


@pytest.mark.parametrize("cams", [(1, 7), (1, 8), (7, 8)])
def test_two_cameras_are_enough_for_the_height(g, run, cams):
    clock, time = _clock({1: .040, 7: -.035, 8: .010}, 300), run[1]
    at = np.array([-212., 112.])
    o = CF.fuse(_stand_up(g, clock, time, at, cams, lambda t: 15 * np.clip(min(t - 1., 2.2 - t) / .25, 0, 1)), clock, time, g, say=None)
    assert (o.n_cams == 2).mean() > .95
    top = (time > 1.4) & (time < 1.9)
    assert np.abs(o.neck_height[top] - 19.9).max() < 2 and np.linalg.norm(o.neck[top] - at, axis=1).max() < 1


def test_the_height_is_remembered_when_one_camera_is_left(g, run):
    clock, time = _clock({1: .040, 7: -.035, 8: .010}, 300), run[1]
    at = np.array([-212., 112.])                              # beside node 401, seen by cameras 1, 7 and 8
    gone = {(q, i) for q in (7, 8) for i in range(45, 57)}    # only camera 1 for 0.4 s, in the middle of it
    v = _stand_up(g, clock, time, at, (1, 7, 8), lambda t: 15 * np.clip(min(t - 1., 2.6 - t) / .25, 0, 1), drop=gone)
    o = CF.fuse(v, clock, time, g, say=None)
    assert np.nanmax(np.linalg.norm(o.neck - at, axis=1)) < 1.5
    assert np.nanmax(np.linalg.norm(np.diff(o.neck, axis=0), axis=1)) < .6


def test_an_unsure_camera_does_not_pull_the_position(g, run):
    """Camera 4 is 4 cm off, but says itself that it is not sure."""
    clock, time, path = run
    v = _views(g, clock, lambda t: path(1), lambda t: 0., (3, 4), time)
    m = v["view_camera"] == 4
    v["view_xy"][m] += [0, 10.5]
    v["view_p"][m] = .3
    o = CF.fuse(v, clock, time, g, say=None)
    assert np.nanmax(np.linalg.norm(o.neck - path(1), axis=1)) < .15
    assert np.isnan(o.apart).all()                                        # an unsure view says nothing about the agreement


def test_the_hand_over_between_cameras_is_smooth(g, run):
    """Both cameras are sure, but 2 cm apart: no jump when one of them stops or starts."""
    clock, time, path = run
    drop = {(4, i) for i in range(0, 30)} | {(3, i) for i in range(60, 90)}
    v = _views(g, clock, lambda t: path(1), lambda t: 0., (3, 4), time, drop=drop)
    v["view_xy"][v["view_camera"] == 4] += [0, 5.3]
    o = CF.fuse(v, clock, time, g, say=None)
    y = o.neck[:, 1] - path(1)[1]
    assert abs(y[20]) < .1 and 1.6 < y[80] < 2.4 and np.nanmedian(o.apart[30:60]) == pytest.approx(y[80], abs=.1)
    assert np.nanmax(np.abs(np.diff(y))) < .45


def test_expected_error_of_the_head_direction(g, run):
    clock, time, path = run
    err = {}
    for p in (.95, .8, .7, .5):
        v = _views(g, clock, lambda t: path(1), lambda t: 0., (3,), time)
        v["view_p"][:, :4] = p
        o = CF.fuse(v, clock, time, g, say=None)
        err[p] = np.nanmedian(o.head_err)
        assert np.isfinite(o.head_deg).all() == (p > .6) and np.isfinite(o.neck).all()
    assert err[.95] < 10 < err[.8] < err[.7] < CF.HEAD_MAX_ERROR and np.isnan(err[.5])


def test_a_model_can_bring_its_own_table(g, run):
    clock, time, path = run
    v = _views(g, clock, lambda t: path(1), lambda t: 0., (3,), time)
    a = CF.fuse(v, clock, time, g, say=None)
    v["info"] = json.dumps({**json.loads(v["info"]), "error_at_certainty": [[0, 1], [3., 3.]]})
    b = CF.fuse(v, clock, time, g, say=None)
    assert np.nanmedian(b.head_err) > 2 * np.nanmedian(a.head_err)


def test_researcher_over_two_cameras_is_one(g):
    maps = g.mosaic_maps()
    x0, y0, _, _, m = maps[4]                                          # around the border between cameras 3 and 4
    edge = np.array([x0, y0 + 60.])
    f = []
    for q, (a, b) in ((3, (-40, 0)), (4, (0, 50))):
        c = np.array([[edge[0] + a, edge[1]], [edge[0] + b, edge[1] + 70]])
        uv = g.maze_to_camera(q, g.from_picture(np.array([[x, y] for x in c[:, 0] for y in c[:, 1]])), g.heights["picture"])
        f.append([6, q, 2, .9, *uv.min(0), *uv.max(0), 0, 0, 0, 0])
    r = CF.researchers(np.array(f), g, 12, 2)
    assert len(r[6]) == 1 and len(r[7]) == 1 and not r[8] and not r[5]
    a, b, c, d = r[6][0]
    assert abs((a + c) / 2 - (edge[0] + 5)) < 6 and c - a == pytest.approx(90, abs=8)
