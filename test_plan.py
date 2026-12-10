"""Checks on the rollout planner. Run: python -m pytest test_plan.py -q

These test the *mechanism* -- that rollouts are isolated, that holding is the
baseline, that the budget is honoured -- not which card it picks. Which card
it picks depends on uncalibrated sim constants and will change in Phase 2.5.
"""

import copy
import time

import numpy as np
import pytest

import plan
import scripted
from cards import BY_NAME
from sim import TICK, Sim
from state import NOOP, encode_action


def advance(sim, seconds):
    for _ in range(round(seconds / TICK)):
        if sim.over:
            break
        sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))


def busy_sim(seed=3, after=20.0, min_cands=3):
    """A sim parked on a tick where the rules have a real choice."""
    sim = Sim(seed=seed)
    while not sim.over:
        if sim.t > after and len(scripted.candidates(sim.state_for(+1))) >= min_cands:
            return sim
        sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))
    raise AssertionError("no tick with enough candidates")


# --------------------------------------------------------------- evaluation

def test_value_is_zero_sum_at_the_start():
    sim = Sim(seed=0)
    assert plan.value(sim, +1) == pytest.approx(0.0)
    assert plan.value(sim, -1) == pytest.approx(0.0)


def test_value_is_antisymmetric():
    sim = busy_sim()
    assert plan.value(sim, +1) == pytest.approx(-plan.value(sim, -1))


def test_damaging_their_tower_raises_our_value():
    sim = Sim(seed=0)
    before = plan.value(sim, +1)
    tower = sim.towers(-1)[0]
    tower.hp *= 0.5
    assert plan.value(sim, +1) > before


def test_destroying_a_tower_beats_leaving_it_at_one_percent():
    sim = Sim(seed=0)
    tower = sim.towers(-1)[0]
    tower.hp = tower.max_hp * 0.01
    nearly = plan.value(sim, +1)
    tower.hp = 0.0
    assert plan.value(sim, +1) > nearly + 1.0, "a crown is worth more than 1% HP"


def test_material_credits_units_that_have_advanced():
    sim = Sim(seed=0, shuffle=False)     # pin the hand; this is not a deck test
    knight = BY_NAME["Knight"].id
    sim.sides[+1].elixir = 10.0
    assert sim.apply(+1, encode_action(knight, 9, 20))
    advance(sim, 1.5)
    back = plan._material(sim, +1)
    for e in sim.entities:
        if not e.is_tower:
            e.y = 10.0           # same unit, much further up the arena
    assert plan._material(sim, +1) > back


# --------------------------------------------------------------- rollouts

def test_rollout_does_not_touch_the_real_sim():
    sim = busy_sim()
    before = copy.deepcopy(sim.entities), sim.ticks, sim.sides[+1].elixir
    plan.rollout(sim, +1, NOOP)
    assert sim.ticks == before[1]
    assert sim.sides[+1].elixir == before[2]
    assert len(sim.entities) == len(before[0])
    for a, b in zip(sim.entities, before[0]):
        assert (a.x, a.y, a.hp) == (b.x, b.y, b.hp)


def test_rollout_is_deterministic_without_noise():
    sim = busy_sim()
    a = plan.rollout(sim, +1, NOOP)
    b = plan.rollout(sim, +1, NOOP)
    assert a == b, "scripted continuations are deterministic, so 1 rollout is exact"


def test_rollout_with_noise_actually_varies():
    sim = busy_sim()
    rng = np.random.default_rng(0)
    vals = {plan.rollout(sim, +1, NOOP, noise=0.5, rng=rng) for _ in range(6)}
    assert len(vals) > 1, "a noisy opponent should produce a spread"


def test_rollout_advances_the_copy_by_the_horizon():
    sim = busy_sim()
    plan.rollout(sim, +1, NOOP, horizon=2.0)   # must not advance the original
    assert sim.ticks == busy_sim().ticks


def test_rollout_respects_the_clock_near_the_end():
    sim = Sim(seed=0)
    sim.ticks = round(178.0 / TICK)            # 2s left, 8s horizon
    plan.rollout(sim, +1, NOOP, horizon=8.0)   # must not hang or overrun


# --------------------------------------------------------------- planning

def test_plan_returns_none_when_there_is_nothing_to_decide():
    sim = Sim(seed=0)
    sim.sides[+1].elixir = 0.0
    assert plan.plan(sim, +1) is None
    assert plan.policy(sim, +1) == NOOP


def test_plan_only_ever_returns_a_legal_action():
    for seed in range(4):
        sim = busy_sim(seed=seed, min_cands=1)
        p = plan.plan(sim, +1)
        assert p is not None
        if p.action != NOOP:
            assert sim.state_for(+1).action_mask()[p.action]


def test_holding_is_always_evaluated_even_on_a_zero_budget():
    sim = busy_sim()
    p = plan.plan(sim, +1, budget_ms=0.0)
    assert p.rollouts >= 1, "the hold baseline is never skipped"
    assert p.action == NOOP, "no placement was measured, so none can be trusted"


def test_the_budget_is_honoured():
    sim = busy_sim(min_cands=3)
    slow = plan.plan(sim, +1, budget_ms=10_000.0)
    t0 = time.perf_counter()
    fast = plan.plan(sim, +1, budget_ms=30.0)
    assert (time.perf_counter() - t0) * 1e3 < 300.0
    assert fast.rollouts <= slow.rollouts


def test_candidates_are_tried_in_the_rules_preference_order():
    sim = busy_sim(min_cands=3)
    cands = sorted(scripted.candidates(sim.state_for(+1)),
                   key=lambda c: c.score, reverse=True)
    # A budget that allows exactly one placement must spend it on the rules'
    # favourite, so a tight budget degrades to "scripted, verified".
    p = plan.plan(sim, +1, budget_ms=1e9, max_candidates=1)
    assert p.action in (NOOP, cands[0].action)


def test_the_gain_is_measured_against_holding_not_against_rivals():
    sim = busy_sim(min_cands=3)
    p = plan.plan(sim, +1)
    if p.action != NOOP:
        hold = plan.rollout(sim, +1, NOOP)
        assert p.gain == pytest.approx(plan.rollout(sim, +1, p.action) - hold,
                                       abs=1e-9)
        assert p.gain > 0.0, "a play must beat doing nothing to be chosen"


def test_a_planned_decision_fits_the_deploy_delay():
    sim = busy_sim(min_cands=3)
    p = plan.plan(sim, +1)
    assert p.ms < 1000.0, "CR's own deploy delay is ~1000ms; we must fit inside"


def test_spells_need_a_minimum_gain():
    import plan
    assert 0 < plan.SPELL_MIN_GAIN <= 0.1
