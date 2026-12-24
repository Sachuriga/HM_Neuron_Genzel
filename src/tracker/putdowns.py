"""Were the trials run in the order and from the start nodes of RecordingMeta.xlsx?

The tracker waits for the rat at the start node of the next planned trial. If the
rows are in another order than the trials were run, or the rat was put on another
node, trials are missed or get the goal and type of another trial. This module looks
at the whole session instead: every time the rat was put down (:func:`find_putdowns`),
matched against all planned trials at once (:func:`match_session`).

A put-down: no accepted rat for ``MIN_GAP_S`` (it is carried: hidden by, or inside the
box of, the researcher), then the rat again somewhere else, with a researcher near and
staying there. In Rat6 20260720 and 20260721 this finds the 48 starts after the first
trial, on the frame the tracker started them, and nothing else (shortest gap 21.5 s).
"""
from __future__ import annotations

import math
from bisect import bisect_left
from dataclasses import dataclass, field, replace

MIN_GAP_S = 8.0           # rat not seen for this long before it is put down
MIN_MOVE_PX = 90          # and seen again at least this far away (display pixels)
RESEARCHER_PX = 250       # a researcher this near, 5 s before to 3 s after
STAY_S, STAY_SHARE = 10.0, 0.35   # and the rat is seen in this share of the next frames
NODE_PX = 90              # a put-down belongs to a start node within this distance (one node off is usual)
CLEAR_PX = 40             # another matching must be worse by this much per changed trial
GOAL_PX = 100             # the rat was at the goal at the end of the trial
HELD_S = 15.0             # a rat shown in the hand is put down within this time ...
HELD_PX, HELD_SHARE = 60, 0.8     # ... and until then a researcher is this near in this share of the frames
HELD_GAP_S = 1.0          # carried on: not seen for this long, then seen MIN_MOVE_PX away


@dataclass
class Putdown:
    frame: int
    time: float                    # s in the video
    pos: tuple
    node: str
    gap: float                     # s without a rat before it
    last_pos: tuple | None = None  # where the rat was before the next pick-up
    later: tuple = ()              # put-downs a few seconds later, if the rat may still have been in the hand here


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def nearest_node(pos, nodes):
    return min(nodes, key=lambda k: _dist(pos, nodes[k]))


def find_putdowns(frames, nodes, fps):
    """``frames``: one ``(frame, seconds, rat or None, [researchers], looked)`` per video
    frame, positions in display pixels; ``looked`` is False where the tracker skipped the
    detection because nothing moved. Returns the :class:`Putdown` list in time order."""
    seen = [i for i, f in enumerate(frames) if f[2] is not None]
    out = []
    for a, b in zip([None] + seen[:-1], seen):
        fr = frames[b]
        if a is not None:
            gap = fr[1] - frames[a][1]
            if gap < MIN_GAP_S or _dist(fr[2], frames[a][2]) < MIN_MOVE_PX:
                continue
            near = [_dist(fr[2], r) for f in frames[max(0, b - int(5 * fps)):b + int(3 * fps)] for r in f[3]]
            if not near or min(near) > RESEARCHER_PX:
                continue
        else:
            gap = fr[1]
        after = [f for f in frames[b:b + int(STAY_S * fps)] if f[4]]
        if sum(f[2] is not None for f in after) < STAY_SHARE * max(len(after), 1):
            continue
        if out:
            out[-1].last_pos = frames[a][2]
        out.append(Putdown(fr[0], fr[1], tuple(fr[2]), nearest_node(fr[2], nodes), gap,
                           later=_later(frames, seen, b, nodes, fps)))
    if out and seen:
        out[-1].last_pos = tuple(frames[seen[-1]][2])
    return out


def _later(frames, seen, b, nodes, fps):
    """The rat may still be held at ``frames[b]``: places where it is seen again within ``HELD_S``,
    ``MIN_MOVE_PX`` away after a short gap, while a researcher was right beside it until then."""
    fr, out, near = frames[b], [], []
    k = bisect_left(seen, b)
    for a, c in zip(seen[k:], seen[k + 1:]):
        near.append(min((_dist(frames[a][2], r) for r in frames[a][3]), default=1e9) <= HELD_PX)
        if frames[c][1] - fr[1] > HELD_S or sum(near) < HELD_SHARE * len(near):
            break
        gap, pos = frames[c][1] - frames[a][1], frames[c][2]
        if gap < HELD_GAP_S or _dist(pos, fr[2]) < MIN_MOVE_PX:
            continue
        after = [f for f in frames[c:c + int(STAY_S * fps)] if f[4]]
        if sum(f[2] is not None for f in after) >= STAY_SHARE * max(len(after), 1):
            out.append(Putdown(frames[c][0], frames[c][1], tuple(pos), nearest_node(pos, nodes), gap))
            break
    return tuple(out)


def not_in_hand(putdowns, starts):
    """A rat held near another node looks like a put-down there. Where a put-down is not at the start
    of its trial, but the rat was on that start a few seconds later (:func:`_later`), the later one
    counts. Returns the put-downs and the ones replaced; nothing changes without one per trial."""
    if len(putdowns) != len(starts):
        return putdowns, []
    out, gone = [], []
    for p, s in zip(putdowns, starts):
        q = next((q for q in p.later if _dist(q.pos, s) <= NODE_PX), None) if _dist(p.pos, s) > NODE_PX else None
        if q is not None:
            gone.append(p)
        out.append(p if q is None else replace(q, gap=p.gap + q.time - p.time, last_pos=p.last_pos))
    return out, gone


@dataclass
class Match:
    kind: str                      # "as planned", "order", "wrong node" or "unsure"
    rows: list = field(default_factory=list)      # per put-down: the 0-based planned row, or None
    notes: list = field(default_factory=list)


def _cost(p, start, goal):
    """How badly put-down ``p`` fits a planned trial, in pixels."""
    c = min(_dist(p.pos, start), 400.0)
    if goal is not None and p.last_pos is not None:   # tells trials from the same node apart
        c += 0.0 if _dist(p.last_pos, goal) <= GOAL_PX else 30.0
    return c


def match_session(putdowns, starts, goals):
    """``starts`` / ``goals``: pixel positions of the planned trials, in metafile order."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    n, m = len(putdowns), len(starts)
    if not n or not m:
        return Match("unsure", [], ["no put-down found" if not n else "no planned trials"])
    C = np.array([[_cost(p, s, g) for s, g in zip(starts, goals)] for p in putdowns])
    D = np.array([[_dist(p.pos, s) for s in starts] for p in putdowns])
    rows = list(range(min(n, m))) + [None] * max(0, n - m)
    notes = []
    if n != m:
        notes.append(f"{n} put-downs for {m} planned trials")
    planned_ok = [r is not None and D[i, r] <= NODE_PX for i, r in enumerate(rows)]
    order_bias = 0.01 * np.abs(np.arange(n)[:, None] - np.arange(m)[None, :])   # ties: as planned
    i, j = linear_sum_assignment(C + order_bias)
    fits = {a: b for a, b in zip(i.tolist(), j.tolist()) if D[a, b] <= NODE_PX}
    if n == m and len(fits) == n:                 # every put-down has a row of its own
        moved = [a for a in range(n) if fits[a] != a]
        gain = sum(C[a, a] for a in moved) - sum(C[a, fits[a]] for a in moved)
        if moved and gain >= CLEAR_PX * len(moved):
            return Match("order", [fits[a] for a in range(n)], notes)
        if all(planned_ok):
            return Match("as planned", rows, notes)
        return Match("unsure", [fits[a] for a in range(n)],
                     notes + ["another order fits, but hardly better than the planned one"])
    if n == m and all(planned_ok):
        return Match("as planned", rows, notes)

    # Most trials are where they were planned: look at the others only. If they fit each
    # other's rows the plan is mixed up; if none fits any, the rat was put elsewhere.
    rest = [a for a in range(n) if not planned_ok[a]]
    if n == m and len(rest) <= max(1, n // 4):
        i, j = linear_sum_assignment((C + order_bias)[np.ix_(rest, rest)])
        new = {rest[x]: rest[y] for x, y in zip(i, j)}
        good = [a for a in rest if D[a, new[a]] <= NODE_PX]
        if not good:
            return Match("wrong node", rows, notes)
        # some rows exchanged and some put-downs elsewhere: too much to decide alone
        return Match("unsure", [new[a] if a in good else (a if planned_ok[a] else None) for a in range(n)],
                     notes + [f"{len(rest) - len(good)} put-down(s) fit no planned trial"])

    off = n - len(fits)
    return Match("unsure", [fits.get(a) for a in range(n)],
                 notes + ([f"{off} put-down(s) fit no planned trial"] if off else []))


def without_surplus(putdowns, starts, goals):
    """More put-downs than trials (the researcher led the rat by hand for a while and let it go again):
    leaves out the surplus ones, but only when every trial then has a put-down of its own and leaving
    out any other one would fit clearly worse. Returns the put-downs to use and the ones left out."""
    from itertools import combinations
    from scipy.optimize import linear_sum_assignment
    n, m = len(putdowns), len(starts)
    if not 0 < n - m <= 2:
        return putdowns, []

    def cost(gone):
        P = [_dist_row(p, starts) for i, p in enumerate(putdowns) if i not in gone]
        i, j = linear_sum_assignment([[min(d, 400.) for d in r] for r in P])
        d = [P[a][b] for a, b in zip(i, j)]
        return sum(d) if max(d) <= NODE_PX else float("inf")

    ways = sorted((cost(g), g) for g in combinations(range(n), n - m))
    if ways[0][0] == float("inf") or len(ways) > 1 and ways[1][0] - ways[0][0] < CLEAR_PX:
        return putdowns, []
    gone, keep = ways[0][1], []
    for i, p in enumerate(putdowns):
        if i not in gone:
            keep.append(replace(p))
        elif keep:                                        # the trial before it goes on
            keep[-1].last_pos = p.last_pos
    if match_session(keep, starts, goals).kind not in ("as planned", "order"):
        return putdowns, []
    return keep, [putdowns[i] for i in gone]


def _dist_row(p, starts):
    return [_dist(p.pos, s) for s in starts]


def report(match, putdowns, start_names, goal_names, nodes):
    """Lines for the log, the console and trial_order_check.txt."""
    mmss = lambda s: f"{int(s // 60):02d}:{s % 60:04.1f}"
    head = {"as planned": "The trials were run as planned.",
            "order": "The trials were run in ANOTHER ORDER than the rows of RecordingMeta.xlsx.",
            "wrong node": "The rat was put on another node than planned in some trials.",
            "unsure": "The put-downs do not clearly fit the planned trials - please check by hand."}
    lines = [head[match.kind]] + [f"  ({n})" for n in match.notes]
    lines.append("  run  put down  node   planned row: start node, goal")
    for k, p in enumerate(putdowns):
        r = match.rows[k] if k < len(match.rows) else None
        if r is None:
            what = "no planned trial fits"
        else:
            what = f"{r + 1:>2}: {start_names[r]}, {goal_names[r] if r < len(goal_names) else '?'}"
            d = _dist(p.pos, nodes[str(start_names[r])])
            if d > NODE_PX:
                what += f"   <- put on {p.node} instead ({d:.0f} px away)"
            elif match.kind == "order" and r != k:
                what += "   <- another place in the order"
        lines.append(f"  {k + 1:>3}  {mmss(p.time)}   {p.node:>4}   {what}")
    left = sorted(set(range(len(start_names))) - {r for r in match.rows if r is not None})
    if left and match.kind != "as planned":
        lines.append("  planned but not found: row " + ", ".join(str(r + 1) for r in left))
    return lines
