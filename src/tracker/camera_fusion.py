"""Step 4 on the 12 separate eye videos (TRACK_MODE = cameras), part 2: one rat from all views.

Reads what camera_tracker.py saw in each camera and gives, for every session frame,

  * the 13 body points in the maze (cm), measured at exactly the session time of the frame;
  * the position of the rat = its NECK, the mid back beside it;
  * the head direction in degrees;
  * the researchers, for the trial rules.

Only numpy: takes seconds and can be repeated without the videos.

Head direction: 0 = to the right on the maze map, 90 = up, counter-clockwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from maze_geometry import MazeGeometry

RAT, RESEARCHER = 1, 2
SURE = .55                 # a find this certain is a rat (tested: rat_outline_v1)
MAYBE = .30                # ... this one only next to a sure one, in place or in time
HELD = .08                 # this share of the rat's outline under a researcher: it is in the hand
HELD_GAP_S = .5            # a shorter pause between two such moments: still in the hand
FREE_S = 1.                # let go means free for at least this long ...
TOUCH_CM = 20              # ... when a researcher is this near
MIN_P = .30                # a keypoint below this certainty does not count
SAME_RAT_CM = 14           # two views further apart are not the same animal (one is a mirror image)
SPLIT_CM = 5               # neck further apart than this in two cameras: only the better view counts
SURE_CM = 2.5              # only views with a neck this good say whether the cameras agree
HEAD_MAX_ERROR = 35.       # degrees: a head direction with a larger expected error is left out
RAMP = 8                   # frames in which a camera takes over from another one, so the position does not jump
# Expected error (cm) of a keypoint at a given certainty, from 349 labelled frames that the networks
# had not seen. A model folder can bring its own (keypoints.json: "error_at_certainty").
ERROR_AT_CERTAINTY = ((0., .2, .35, .45, .55, .65, .75, .85, .95, 1.), (20., 10., 7., 5.5, 4.3, 2.9, 2.3, 1.2, .7, .55))
FILL_S = .3                # gaps up to this long are filled
MAX_SPEED = 300.           # cm/s: faster is a mistake
RESEARCHER_CONF = .50

# mean head seen from above, cm, forward = +x, the rat's right = +y (375 labelled frames)
HEAD = {"snout": (3.91, 0.), "leftear": (-.20, -2.51), "rightear": (-.19, 2.51), "midbrain": (0., 0.)}
# a hidden point from the others: weights from the labelled frames (error 0.2 to 0.4 cm), best rule first
RULES = {
    "neck": [{"midbrain": .555, "upperback": .445}, {"midbrain": .547, "leftshoulder": .227, "rightshoulder": .226},
             {"leftear": .287, "rightear": .285, "upperback": .428}, {"midbrain": 1.662, "snout": -.662},
             {"upperback": 1.95, "midbody": -.95}],
    "midbody": [{"upperback": .502, "lowerback": .498}, {"lefthip": .256, "righthip": .257, "upperback": .487},
                {"lowerback": 1.962, "tailbase": -.962}, {"neck": .509, "tailbase": .491}],
}
# lengths that every believable rat has (cm)
LENGTHS = {("neck", "tailbase"): (5., 19.), ("midbrain", "neck"): (1.2, 4.2), ("leftear", "rightear"): (2.5, 7.),
           ("snout", "midbrain"): (2., 6.), ("neck", "midbody"): (2.5, 10.), ("midbody", "tailbase"): (2.3, 10.5)}

# where a value comes from
NONE, SEEN, FROM_OTHER_POINTS, FILLED = 0, 1, 2, 3


@dataclass
class Fused:
    points: list                                  # names of the 13 points
    time: np.ndarray                              # session seconds
    xy: np.ndarray                                # (n, 13, 2) cm, NaN = not seen
    p: np.ndarray                                 # (n, 13) certainty
    neck: np.ndarray                              # (n, 2) cm
    neck_from: np.ndarray                         # NONE / SEEN / FROM_OTHER_POINTS / FILLED
    midback: np.ndarray
    head_deg: np.ndarray                          # degrees, NaN = uncertain
    head_from: np.ndarray
    conf: np.ndarray                              # best detector certainty
    n_cams: np.ndarray                            # cameras that agree on the rat
    cams: np.ndarray                              # bit q-1 set: camera q was used
    apart: np.ndarray                             # cm between the necks of the cameras (NaN with one)
    held: np.ndarray                              # True: a rat, but in the hand of a researcher
    found: np.ndarray                             # True: a rat was found at all (also when held)
    head_err: np.ndarray = None                   # expected error of the head direction (degrees; two of three frames are better)
    best_view: np.ndarray = None                  # row of the best camera view in the table of camera_tracker, -1 = none
    researchers: list = field(default_factory=list)      # per frame: [(x1, y1, x2, y2)] in the tracking picture
    info: dict = field(default_factory=dict)


# ------------------------------------------------------------------------- one camera -> maze
def views_in_maze(v, clock, time, g, points):
    """Every view's keypoints in the maze (cm), moved to the session time of the frame with the
    movement between the camera's own neighbouring pictures."""
    F, Q, E = v["view_frame"], v["view_camera"].astype(int), v["view_eye_frame"]
    uv, p = v["view_xy"].astype(float), v["view_p"].astype(float)
    k = len(points)
    h = np.array([g.heights.get(n, g.heights["default"]) for n in points])
    M = np.full(uv.shape, np.nan)
    for q in np.unique(Q):
        m = np.flatnonzero(Q == q)
        m = m[np.argsort(E[m], kind="stable")]
        W = g.camera_to_maze(q, uv[m].reshape(-1, 2), np.tile(h, len(m))).reshape(len(m), k, 2)
        t = clock.cams[q][E[m]][:, None] + (clock.column(q, uv[m][..., 0]) - 299.5) * clock.delay_per_px
        late = time[F[m]][:, None] - t                                       # seconds to move, at most half a frame + the exposure delay
        body = np.nanmean(W, 1)
        vel = np.zeros_like(W)
        e = E[m]
        # the same rat one picture later / earlier (there can be two finds per picture)
        after, before = np.full(len(m), -1), np.full(len(m), -1)
        for step in (1, 2):
            j = np.arange(len(m) - step)
            ok = (e[j + step] - e[j] == 1) & (np.hypot(*(body[j + step] - body[j]).T) < 12)
            a = j[ok & (after[j] < 0)]
            after[a] = a + step
            b = j[ok] + step
            b = b[before[b] < 0]
            before[b] = b - step
        both = (after >= 0) & (before >= 0)
        only_a, only_b = (after >= 0) & ~both, (before >= 0) & ~both
        dt = 1 / 30.006
        vel[both] = (W[after[both]] - W[before[both]]) / (2 * dt)
        vel[only_a] = (W[after[only_a]] - W[only_a]) / dt
        vel[only_b] = (W[only_b] - W[before[only_b]]) / dt
        fast = np.linalg.norm(vel, axis=2) > MAX_SPEED
        vel[fast] = 0
        M[m] = W + vel * late[..., None]
    return M, p


def believable(M, p, points):
    """Share of the body lengths that a rat can have, per view (0..1)."""
    ix = {n: i for i, n in enumerate(points)}
    ok = np.zeros(len(M))
    n = np.zeros(len(M))
    for (a, b), (lo, hi) in LENGTHS.items():
        d = np.linalg.norm(M[:, ix[a]] - M[:, ix[b]], axis=1)
        w = np.minimum(p[:, ix[a]], p[:, ix[b]])
        ok += w * ((d > lo) & (d < hi))
        n += w
    return ok / np.maximum(n, 1e-6)


# ------------------------------------------------------------------------- all cameras -> one rat
def fuse(v, clock, time, geometry=None, say=print):
    """`v`: the .npz of camera_tracker.track_views (or its dict). Returns a Fused."""
    g = geometry or MazeGeometry()
    info = json.loads(str(v["info"]))
    points = info["points"]
    ix = {n: i for i, n in enumerate(points)}
    k, n = len(points), len(time)
    F, Q = v["view_frame"], v["view_camera"].astype(int)
    conf, held = v["view_conf"].astype(float), v["view_held"].astype(float)
    M, p = views_in_maze(v, clock, time, g, points)
    good = believable(M, p, points)
    centre = np.nanmean(M[:, [ix["neck"], ix["midbody"], ix["tailbase"]]], 1)
    away = np.zeros(len(M))
    for q in np.unique(Q):
        m = Q == q
        away[m] = g.off_axis(q, centre[m])
    path = g.distance_to_path(centre) if len(M) else np.zeros(0)
    # one number per view: certain, seen from above, looks like a rat, on the path
    mean_p = p.mean(1)
    score = conf * (.35 + mean_p) * (.3 + good) / (1 + (away / 110) ** 2) * np.where(path < 9, 1., .4)
    usable = (mean_p > .25) & (good > .5) & (path < g.path_width / 2 + 9)

    out = Fused(points, np.asarray(time, float), np.full((n, k, 2), np.nan), np.zeros((n, k)), np.full((n, 2), np.nan),
                np.zeros(n, np.int8), np.full((n, 2), np.nan), np.full(n, np.nan), np.zeros(n, np.int8), np.zeros(n),
                np.zeros(n, np.int8), np.zeros(n, np.int16), np.full(n, np.nan), np.zeros(n, bool), np.zeros(n, bool),
                np.full(n, np.nan), np.full(n, -1))
    order = np.lexsort((-score, F))
    order = order[usable[order]]
    starts = np.flatnonzero(np.r_[True, np.diff(F[order]) != 0]) if len(order) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(order)]

    # --- which place is the rat? groups of views at one place, first pass without memory
    groups = {}
    for a, b in zip(starts, ends):
        left, gs = list(order[a:b]), []
        while left:
            i = left[0]
            near = [j for j in left if np.hypot(*(centre[j] - centre[i])) < SAME_RAT_CM and (j == i or Q[j] != Q[i])]
            left = [j for j in left if j not in near]
            gs.append(near)
        groups[int(F[order[a]])] = gs
    frames = sorted(groups)
    chosen, last_f, last_c = {}, -10 ** 9, None
    sure_at = {}
    for f in frames:                                       # frames with a sure find
        s = [gr for gr in groups[f] if max(conf[gr]) >= SURE]
        if s:
            sure_at[f] = s
    for f in frames:
        best = None
        for gr in groups[f]:
            sc = score[gr].sum()
            c = centre[gr[0]]
            dt = (f - last_f) / 30.
            near = last_c is not None and dt < 2 and np.hypot(*(c - last_c)) < 15 + MAX_SPEED * dt
            if near:
                sc *= 1.6
            sure = max(conf[gr]) >= SURE
            if not sure:                                   # needs a sure find near by, within half a second
                if max(conf[gr]) < MAYBE:
                    continue
                ok = near and dt < .5
                if not ok:
                    for d in range(1, 16):
                        if any(np.hypot(*(centre[h[0]] - c)) < 15 + 10 * d for h in sure_at.get(f + d, [])):
                            ok = True
                            break
                if not ok:
                    continue
            if best is None or sc > best[0]:
                best = (sc, gr)
        if best is not None:
            chosen[f] = best[1]
            last_f, last_c = f, centre[best[1][0]]

    # --- which views of that place agree?
    axis = lambda j: M[j, ix["neck"]] - M[j, ix["tailbase"]]
    before = None                                           # body axis of the last frame
    before_f = -10 ** 9
    table = info.get("error_at_certainty") or ERROR_AT_CERTAINTY
    err = np.interp(p, *table)
    used = {}
    for f in sorted(chosen):
        gr = np.array(chosen[f])
        out.found[f] = True
        out.conf[f] = conf[gr].max()
        w_held = (score[gr] * held[gr]).sum() / score[gr].sum()
        out.held[f] = w_held > HELD
        if len(gr) > 1:                                     # one camera took the tail for the head?
            A = np.array([axis(j) for j in gr])
            A /= np.linalg.norm(A, axis=1)[:, None] + 1e-9
            side = A @ A[0] > -.2
            if not side.all():
                s = np.array([score[gr[side]].sum(), score[gr[~side]].sum()])
                if before is not None and f - before_f < 10:
                    s *= [1.5 if A[side].mean(0) @ before > 0 else .67, 1.5 if A[~side].mean(0) @ before > 0 else .67]
                gr = gr[side] if s[0] >= s[1] else gr[~side]
            sure = err[gr, ix["neck"]] <= SURE_CM
            nk = M[gr, ix["neck"]]
            d = np.hypot(*(nk - nk[np.argmax(sure)]).T)     # from the best sure view (from the best one if none is sure)
            if sure.sum() > 1:
                out.apart[f] = d[sure].max()
            gr = gr[d <= SPLIT_CM]
        used[f] = gr
        a = axis(gr[0])
        if np.isfinite(a).all() and mean_p[gr[0]] > .5:
            before, before_f = a / (np.linalg.norm(a) + 1e-9), f

    # --- merge them; a camera that comes in or drops out does so within RAMP frames
    ramp = _ramps(used, F, Q, err)
    for f, gr in used.items():
        var = err[gr] ** 2 + (.010 * away[gr][:, None]) ** 2     # height of the back is not exact: worse far from the camera
        w = np.where(p[gr] >= MIN_P, ramp[gr][:, None], 0) / var
        s = w.sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.xy[f] = (np.nan_to_num(M[gr]) * w[..., None]).sum(0) / s[:, None]
        out.p[f] = p[gr].max(0)
        out.n_cams[f] = len(set(Q[gr]))
        out.cams[f] = np.bitwise_or.reduce(1 << (Q[gr] - 1))
        out.best_view[f] = gr[0]
    for a, b in _runs(~out.held):                            # a moment free between two moments in the hand
        if a > 0 and b < n and out.time[b] - out.time[a - 1] <= HELD_GAP_S:
            out.held[a:b] = True
    _clean(out, ix)
    _head(out, ix, table)
    out.researchers = researchers(v["finds"], g, n, info["detect_every"])
    _still_in_the_hand(out, g)
    out.info = info
    s = out.found
    if say:
        say(f"[fusion] rat found in {s.sum()} of {n} frames, in the hand in {(out.held & s).sum()}; neck seen {np.mean(out.neck_from[s] == SEEN):.1%}, "
            f"from other points {np.mean(out.neck_from[s] == FROM_OTHER_POINTS):.1%}; two or more cameras {np.mean(out.n_cams[s] > 1):.0%}")
    return out


def _ramps(used, F, Q, err):
    """Weight 0..1 of every used view: grows after its camera starts to see the rat and falls before
    it stops. With one camera alone it has no effect. Also evens out `err` over neighbouring frames of
    the same camera (in place), so that one unsure frame does not move the position."""
    ramp = np.ones(len(F))
    if not used:
        return ramp
    rows = np.concatenate(list(used.values()))
    for q in np.unique(Q[rows]):
        r = rows[Q[rows] == q]
        r = r[np.argsort(F[r])]
        cut = np.flatnonzero(np.diff(F[r]) > 1) + 1
        for run in np.split(r, cut):
            n = len(run)
            k = np.arange(n)
            ramp[run] = np.minimum(1, (np.minimum(k, n - 1 - k) + 1) / RAMP)
            logs = np.log(err[run])
            total = np.cumsum(np.vstack([np.zeros((1, err.shape[1])), logs]), 0)
            a, b = np.maximum(k - 3, 0), np.minimum(k + 4, n)
            err[run] = np.exp((total[b] - total[a]) / (b - a)[:, None])
    return ramp


def _runs(mask):
    """(start, end) of every run of True."""
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def _clean(o, ix):
    """Frames in which head and tail are exchanged, single jumps, hidden neck, short gaps."""
    n = len(o.time)
    ne, tb = ix["neck"], ix["tailbase"]
    a = o.xy[:, ne] - o.xy[:, tb]
    a = a / (np.linalg.norm(a, axis=1)[:, None] + 1e-9)
    ok = np.isfinite(a).all(1)
    idx = np.flatnonzero(ok)
    wrong = np.zeros(n, bool)
    if len(idx) > 5:                                        # against the median direction of +-6 seen frames
        z = a[idx, 0] + 1j * a[idx, 1]
        K = 6
        pad = np.r_[np.full(K, z[0]), z, np.full(K, z[-1])]
        t = np.r_[np.full(K, -1e9), o.time[idx], np.full(K, 1e9)]
        W = np.stack([np.roll(pad, s)[K:-K] for s in range(-K, K + 1)])
        T = np.stack([np.roll(t, s)[K:-K] for s in range(-K, K + 1)])
        W = np.where(np.abs(T - o.time[idx]) < .4, W, np.nan)
        m = np.nanmedian(W.real, 0) + 1j * np.nanmedian(W.imag, 0)
        wrong[idx] = (np.abs(m) > .5) & ((z * np.conj(m)).real < -.3 * np.abs(m))
    o.xy[wrong] = np.nan
    o.p[wrong] = 0
    for name, target in (("neck", o.neck), ("midbody", o.midback)):
        j = ix[name]
        target[:] = o.xy[:, j]
        src = np.where(np.isfinite(target).all(1), SEEN, NONE).astype(np.int8)
        for rule in RULES[name]:
            miss = src == NONE
            if not miss.any():
                break
            e = sum(w * o.xy[:, ix[q]] for q, w in rule.items())
            m = miss & np.isfinite(e).all(1)
            target[m] = e[m]
            src[m] = FROM_OTHER_POINTS
        # a single jump there and back
        i = np.flatnonzero(src > 0)
        if len(i) > 2:
            d1, d2 = np.diff(o.time[i])[:-1], np.diff(o.time[i])[1:]
            v1 = np.hypot(*np.diff(target[i], axis=0)[:-1].T) / np.maximum(d1, 1e-3)
            v2 = np.hypot(*np.diff(target[i], axis=0)[1:].T) / np.maximum(d2, 1e-3)
            back = np.hypot(*(target[i][2:] - target[i][:-2]).T) / np.maximum(d1 + d2, 1e-3)
            bad = i[1:-1][(v1 > MAX_SPEED) & (v2 > MAX_SPEED) & (back < MAX_SPEED)]
            target[bad] = np.nan
            src[bad] = NONE
        for s, e in _runs(src == NONE):
            if s > 0 and e < n and o.time[e] - o.time[s - 1] <= FILL_S + 1e-6 and \
                    np.hypot(*(target[e] - target[s - 1])) < MAX_SPEED * (o.time[e] - o.time[s - 1]):
                f = ((o.time[s:e] - o.time[s - 1]) / (o.time[e] - o.time[s - 1]))[:, None]
                target[s:e] = target[s - 1] + f * (target[e] - target[s - 1])
                src[s:e] = FILLED
        if name == "neck":
            o.neck_from[:] = src


def _still_in_the_hand(o, g):
    """While a rat is carried over the maze it is sometimes seen well for a few pictures, with the
    glove hidden or not recognised. Really let go, it stays free. A free stretch shorter than FREE_S
    beside a researcher is therefore still the hand; else a trial would begin, and the start node be
    judged, seconds too early."""
    px = g.to_picture(o.neck)
    free = o.found & ~o.held & np.isfinite(px).all(1)
    for a, b in _runs(~free):                               # a few pictures without a find do not end a free stretch
        if a > 0 and b < len(free) and o.time[b] - o.time[a - 1] <= .25 and not o.held[a:b].any():
            free[a:b] = True
    for a, b in _runs(free):
        if o.time[b - 1] - o.time[a] >= FREE_S or b == len(free):
            continue
        near = np.inf
        for i in range(a, b):
            for x1, y1, x2, y2 in o.researchers[i] if np.isfinite(px[i]).all() else ():
                near = min(near, np.hypot(max(x1 - px[i, 0], 0, px[i, 0] - x2), max(y1 - px[i, 1], 0, px[i, 1] - y2)))
        if near <= TOUCH_CM * g.px_per_cm:
            o.held[a:b] = True


def _head(o, ix, table=ERROR_AT_CERTAINTY):
    """Best turn of the mean head onto snout, ears and midbrain, each point counted by its expected error."""
    names = list(HEAD)
    T = np.array([HEAD[k] for k in names])
    X = o.xy[:, [ix[k] for k in names]]
    ph = o.p[:, [ix[k] for k in names]]
    w = np.where((ph >= MIN_P) & np.isfinite(X).all(2), np.interp(ph, *table) ** -2., 0)
    X = np.nan_to_num(X)
    s = np.maximum(w.sum(1), 1e-9)[:, None]
    ct = (w[..., None] * T).sum(1) / s
    cx = (w[..., None] * X).sum(1) / s
    A, B = T[None] - ct[:, None], X - cx[:, None]
    dot = (w * (A * B).sum(2)).sum(1)
    cross = (w * (A[..., 0] * B[..., 1] - A[..., 1] * B[..., 0])).sum(1)
    turn = np.arctan2(cross, dot)                                      # picture axes, y down
    lever = (w * (A ** 2).sum(2)).sum(1)
    spread = np.sqrt(lever / s[:, 0])                                  # how far apart the points used are (cm)
    err = np.degrees(np.maximum(lever, 1e-6) ** -.5)                   # from the expected errors of the points
    c, sn = np.cos(turn), np.sin(turn)
    R = np.stack([np.stack([c, -sn], 1), np.stack([sn, c], 1)], 1)
    rest = np.sqrt((w * ((np.einsum("nij,nkj->nki", R, A) - B) ** 2).sum(2)).sum(1) / s[:, 0])
    body = o.neck - o.midback
    fwd = np.stack([c, sn], 1)
    cosb = (fwd * body).sum(1) / (np.linalg.norm(body, axis=1) + 1e-9)
    ok = ((w > 0).sum(1) >= 2) & (spread > 1.0) & (rest < 1.6) & (err < HEAD_MAX_ERROR) & ~(cosb < -.75)      # a rat cannot turn its head all the way back
    z = np.where(ok, np.exp(1j * turn), np.nan)
    src = np.where(ok, SEEN, NONE).astype(np.int8)
    i = np.flatnonzero(ok)                                             # single frame more than 60 degrees off both neighbours
    if len(i) > 2:
        d = lambda a, b: np.abs(np.angle(a * np.conj(b)))
        close = (np.diff(o.time[i])[:-1] < .15) & (np.diff(o.time[i])[1:] < .15)
        bad = i[1:-1][close & (d(z[i][1:-1], z[i][:-2]) > 1.05) & (d(z[i][1:-1], z[i][2:]) > 1.05) & (d(z[i][:-2], z[i][2:]) < 1.05)]
        z[bad], src[bad] = np.nan, NONE
    for s_, e in _runs(src == NONE):
        if s_ > 0 and e < len(z) and o.time[e] - o.time[s_ - 1] <= FILL_S + 1e-6 and np.abs(np.angle(z[e] * np.conj(z[s_ - 1]))) < 2.1:
            f = (o.time[s_:e] - o.time[s_ - 1]) / (o.time[e] - o.time[s_ - 1])
            z[s_:e] = z[s_ - 1] * np.exp(1j * np.angle(z[e] * np.conj(z[s_ - 1])) * f)
            src[s_:e] = FILLED
            err[s_:e] = max(err[s_ - 1], err[e])
    o.head_err = np.where(src > 0, err, np.nan)
    o.head_deg[:] = np.degrees(-np.angle(z)) % 360                    # minus: y goes down in the picture
    o.head_from[:] = src


# ------------------------------------------------------------------------- researchers
def researchers(finds, g, n, every):
    """Per session frame the boxes of the researchers in the tracking picture. One person is
    seen in parts by several cameras; the parts of different cameras that touch where the
    cameras meet are one box, as they were for a detector that looks at the stitched picture.
    Two boxes of the same camera are two persons, unless one lies mostly inside the other."""
    out = [[] for _ in range(n)]
    r = finds[(finds[:, 2] == RESEARCHER) & (finds[:, 3] >= RESEARCHER_CONF)]
    if not len(r):
        return out
    maps = g.mosaic_maps()
    tile = {q: (x0, y0, x0 + m.shape[1], y0 + m.shape[0]) for q, (x0, y0, _, _, m) in maps.items()}
    boxes = {}
    for q in np.unique(r[:, 1]).astype(int):
        if q not in tile:
            continue
        m = r[r[:, 1] == q]
        x1, y1, x2, y2 = m[:, 4:8].T
        s = np.linspace(0, 1, 5)
        edge = np.concatenate([np.stack([x1[:, None] + s * (x2 - x1)[:, None], np.repeat(y[:, None], 5, 1)], 2) for y in (y1, (y1 + y2) / 2, y2)], 1)
        px = g.to_picture(g.camera_to_maze(q, edge.reshape(-1, 2).clip([0, 0], [599, 799]), g.heights["picture"])).reshape(len(m), -1, 2)
        lo = np.maximum(px.min(1), tile[q][:2])
        hi = np.minimum(px.max(1), tile[q][2:])
        for i, a, b in zip(m[:, 0].astype(int), lo, hi):
            if (b - a > 4).all():
                boxes.setdefault(i, []).append([*a, *b, {int(q)}])
    for i, B in boxes.items():
        B = [list(b) for b in B]
        joined = True
        while joined:
            joined = False
            for a in range(len(B)):
                for b in range(a + 1, len(B)):
                    A_, C = B[a], B[b]
                    w, h = min(A_[2], C[2]) - max(A_[0], C[0]), min(A_[3], C[3]) - max(A_[1], C[1])
                    small = min((A_[2] - A_[0]) * (A_[3] - A_[1]), (C[2] - C[0]) * (C[3] - C[1]))
                    inside = min(w, h) > 0 and w * h > .6 * small
                    if inside or (not A_[4] & C[4] and w >= -8 and h >= -8):
                        B[a] = [min(A_[0], C[0]), min(A_[1], C[1]), max(A_[2], C[2]), max(A_[3], C[3]), A_[4] | C[4]]
                        del B[b]
                        joined = True
                        break
                if joined:
                    break
        for j in range(i, min(i + every, n)):                          # until the next look of the detector
            out[j] = [tuple(round(float(x), 1) for x in b[:4]) for b in B]
    return out
