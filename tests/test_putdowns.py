"""The whole session is matched: another order of the trials, a wrong node, or unsure."""
import csv
import random
from pathlib import Path

import pytest

import putdowns as P

ROOT = Path(__file__).resolve().parents[1]
NODES = {r[0]: (int(r[1]), int(r[2])) for r in csv.reader(open(ROOT / "src/tools/node_list_new.csv"))}
FPS = 30


def _session(starts, goals, wait=10, carried=25, run=20):
    """Frames of a session: put down at a start node, runs to the goal, waits there, is carried."""
    frames, t = [], 0

    def add(n, rat, res):
        nonlocal t
        for _ in range(n * FPS):
            frames.append((t, t / FPS, rat, res, True))
            t += 1

    for s, g in zip(starts, goals):
        add(carried, None, [])
        add(3, NODES[s], [(NODES[s][0] + 60, NODES[s][1])])
        a, b = NODES[s], NODES[g]
        for k in range(run):
            add(1, tuple(a[i] + (b[i] - a[i]) * (k + 1) // run for i in (0, 1)), [])
        add(wait, NODES[g], [])
    return frames


def _match(run_starts, run_goals, plan_starts, plan_goals):
    pd = P.find_putdowns(_session(run_starts, run_goals), NODES, FPS)
    assert [p.node for p in pd] == run_starts
    return P.match_session(pd, [NODES[s] for s in plan_starts], [NODES[g] for g in plan_goals])


STARTS = ["106", "210", "307", "115", "302", "202", "322", "204", "119", "317"]
GOALS = ["421"] * 10


def test_as_planned():
    assert _match(STARTS, GOALS, STARTS, GOALS).kind == "as planned"


def test_shuffled_rows_are_put_back_and_no_wrong_node_is_invented():
    for seed in range(20):
        q = list(range(10))
        random.Random(seed).shuffle(q)
        m = _match(STARTS, GOALS, [STARTS[i] for i in q], GOALS)
        assert m.kind == "order" or q == sorted(q)
        assert m.rows == [q.index(i) for i in range(10)]


def test_rat1_20260305_two_goals_interleaved_by_the_metafile():
    """13 trials: first all with goal 410, then all with 314; the metafile alternates them.
    216 is a start node twice (rows 8 and 12): the goal tells them apart."""
    plan = ["223", "203", "307", "108", "115", "401", "209", "216", "318", "414", "117", "216", "106"]
    goal = ["410", "314"] * 5 + ["410"] * 3
    run = [0, 2, 4, 6, 8, 10, 11, 12, 1, 3, 5, 7, 9]
    m = _match([plan[i] for i in run], [goal[i] for i in run], plan, goal)
    assert m.kind == "order" and m.rows == run


def test_one_wrong_node():
    run = STARTS[:]
    run[4] = "413"
    m = _match(run, GOALS, STARTS, GOALS)
    assert m.kind == "wrong node" and m.rows == list(range(10))


@pytest.mark.parametrize("plan", [STARTS[:-1], STARTS + ["220"]])
def test_another_number_of_trials_is_never_decided_alone(plan):
    assert _match(STARTS, GOALS, plan, ["421"] * len(plan)).kind == "unsure"


def test_a_gap_without_a_move_or_without_a_researcher_is_no_putdown():
    f = _session(STARTS[:2], GOALS[:2])
    n = len(f)
    here, away = NODES["421"], NODES["106"]
    more = [(n + i, (n + i) / FPS, None, [], True) for i in range(20 * FPS)]
    still = more + [(n + i, (n + i) / FPS, here, [away], True) for i in range(20 * FPS, 40 * FPS)]
    alone = more + [(n + i, (n + i) / FPS, away, [], True) for i in range(20 * FPS, 40 * FPS)]
    assert len(P.find_putdowns(f + still, NODES, FPS)) == 2
    assert len(P.find_putdowns(f + alone, NODES, FPS)) == 2


def _held_then_put(first, then, researcher_px=20, gap=3):
    """The researcher shows the rat near `first`, carries it on and puts it on `then`."""
    f = _session(["106"], ["421"])
    t = len(f)

    def add(s, rat, *res):
        nonlocal t
        for _ in range(int(s * FPS)):
            f.append((t, t / FPS, rat, list(res), True))
            t += 1

    a, b = NODES[first], NODES[then]
    add(25, None)
    add(4, a, (a[0] + researcher_px, a[1]))
    add(gap, None, a)
    add(3, b, (b[0] + 60, b[1]))
    add(15, b)
    return P.find_putdowns(f, NODES, FPS)


def test_rat_in_the_hand_near_another_node_is_no_putdown():
    """Rat1 20260326 trial 3: held near 406, put on 317 as planned 7 s later."""
    pd = _held_then_put("406", "317")
    assert [p.node for p in pd] == ["106", "406"]
    put, gone = P.not_in_hand(pd, [NODES["106"], NODES["317"]])
    assert [p.node for p in put] == ["106", "317"] and [p.node for p in gone] == ["406"]
    assert put[1].time == pytest.approx(pd[1].time + 7, abs=.1)
    # put down on another node than planned: still found; and nothing changes when the first place was right
    for plan in ("202", "406"):
        assert P.not_in_hand(pd, [NODES["106"], NODES[plan]]) == (pd, [])


def test_a_rat_that_left_the_researcher_was_put_down():
    pd = _held_then_put("406", "317", researcher_px=120)
    assert P.not_in_hand(pd, [NODES["106"], NODES["317"]]) == (pd, [])
