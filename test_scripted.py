"""Behaviour tests for the scripted bot.

These assert *decisions*, not win rates -- "it answers air with anti-air",
"it holds elixir when nothing is happening". Win rates live in evaluate.py,
because they move whenever the sim constants are recalibrated.
"""

import numpy as np
import pytest

import scripted
from cards import BY_NAME, COSTS
from evaluate import duel, wilson
from scripted import PLAY_THRESHOLD, PUSH_AT, act, biggest_threat, candidates
from sim import Sim, random_policy
from state import (ARENA_H, ELIXIR_MAX, NOOP, OWN_HALF_MIN_Y, Unit,
                   decode_action, initial_state)

KNIGHT = BY_NAME["Knight"].id
GIANT = BY_NAME["Giant"].id
MINIONS = BY_NAME["Minions"].id
ARCHERS = BY_NAME["Archers"].id
ARROWS = BY_NAME["Arrows"].id
MUSKETEER = BY_NAME["Musketeer"].id
SPEAR = BY_NAME["Spear Goblins"].id
MINIPEKKA = BY_NAME["Mini P.E.K.K.A"].id


def board(hand, enemies=(), elixir=ELIXIR_MAX, t=60.0):
    st = initial_state()
    st.hand = list(hand)
    st.own_elixir = elixir
    st.t = t
    st.units = [Unit(cid, -1, x, y, hp) for cid, x, y, hp in enemies]
    return st


def chosen(st):
    a = act(st)
    return None if a == NOOP else decode_action(a)


# ------------------------------------------------------------------ legality

def test_never_emits_an_illegal_action():
    sim = Sim()
    for _ in range(1800):
        assert sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1)), \
            "scripted bot produced an illegal action"


def test_holds_when_it_cannot_afford_anything():
    st = board([GIANT, MUSKETEER, MINIPEKKA, ARCHERS], elixir=1.0)
    assert act(st) == NOOP


# ------------------------------------------------------------------ defence

def test_answers_air_with_anti_air():
    """A Knight cannot touch Minions. The bot must not pick it."""
    st = board([KNIGHT, ARCHERS, GIANT, MINIPEKKA],
               enemies=[(MINIONS, 9.0, 20.0, 1.0)])
    pick = chosen(st)
    assert pick is not None, "an air push must be answered"
    assert pick[0] in (ARCHERS,), f"picked {pick[0]}, which cannot hit air"


def test_refuses_ground_only_cards_against_air_entirely():
    st = board([KNIGHT, MINIPEKKA, GIANT, SPEAR],
               enemies=[(MINIONS, 9.0, 20.0, 1.0)])
    for c in candidates(st):
        if "counter" in c.why:
            assert c.card_id in (SPEAR,), \
                f"{c.card_id} offered as an anti-air counter"


def test_counters_a_tank_with_high_dps():
    st = board([MINIPEKKA, SPEAR, ARCHERS, ARROWS],
               enemies=[(GIANT, 3.0, 20.0, 1.0)])
    pick = chosen(st)
    assert pick is not None and pick[0] == MINIPEKKA, \
        "Mini P.E.K.K.A is the Giant answer in this hand"


def test_places_counters_in_our_own_half():
    st = board([KNIGHT, ARCHERS, GIANT, ARROWS],
               enemies=[(KNIGHT, 5.0, 22.0, 1.0)])
    pick = chosen(st)
    assert pick is not None
    assert pick[2] >= OWN_HALF_MIN_Y, "troops are only legal in our half"


def test_ranged_counters_go_further_back_than_melee():
    enemies = [(KNIGHT, 9.0, 20.0, 1.0)]
    melee = [c for c in candidates(board([KNIGHT, ARROWS, GIANT, MINIPEKKA],
                                          enemies)) if c.card_id == KNIGHT]
    ranged = [c for c in candidates(board([ARCHERS, ARROWS, GIANT, MINIPEKKA],
                                           enemies)) if c.card_id == ARCHERS]
    assert melee and ranged
    assert min(c.y for c in ranged) > min(c.y for c in melee), \
        "archers should sit behind the knight's intercept point"


def test_urgency_rises_as_a_push_gets_deeper():
    shallow = board([KNIGHT], enemies=[(GIANT, 9.0, 17.0, 1.0)])
    deep = board([KNIGHT], enemies=[(GIANT, 9.0, 24.0, 1.0)])
    from scripted import _threat_weight
    assert (_threat_weight(deep.units[0], deep)
            > _threat_weight(shallow.units[0], shallow))


def test_a_tank_outranks_a_cheap_chip_unit():
    st = board([KNIGHT], enemies=[(SPEAR, 2.0, 22.0, 1.0),
                                  (GIANT, 14.0, 19.0, 1.0)])
    assert biggest_threat(st).card_id == GIANT


# ------------------------------------------------------------------ spells

def test_spell_fires_on_a_clump_not_a_single_target():
    clump = [(SPEAR, 9.0, 20.0, 1.0), (SPEAR, 9.4, 20.2, 1.0),
             (SPEAR, 8.7, 20.1, 1.0)]
    st = board([ARROWS, KNIGHT, GIANT, MINIPEKKA], enemies=clump)
    picks = [c for c in candidates(st) if c.card_id == ARROWS]
    assert picks, "arrows must be offered against three clumped goblins"

    lone = board([ARROWS, KNIGHT, GIANT, MINIPEKKA],
                 enemies=[(KNIGHT, 9.0, 20.0, 1.0)])
    assert not [c for c in candidates(lone) if c.card_id == ARROWS], \
        "arrows on one knight is a waste"


# ------------------------------------------------------------------ offence

def test_pushes_when_full_and_unthreatened():
    st = board([GIANT, KNIGHT, ARCHERS, ARROWS], elixir=ELIXIR_MAX)
    pick = chosen(st)
    assert pick is not None and pick[0] == GIANT, "full elixir, empty board"
    # Both are real Giant pushes: at the bridge for pressure, or from the back
    # of the lane so support can be built behind it (full elixir prefers back).
    assert pick[2] in (OWN_HALF_MIN_Y, scripted.BEHIND_KING_Y), "a Giant push"


def test_does_not_push_while_defending():
    st = board([GIANT, MINIPEKKA, ARCHERS, ARROWS], elixir=ELIXIR_MAX,
               enemies=[(GIANT, 3.0, 23.0, 1.0)])
    assert not [c for c in candidates(st) if c.why == "push"], \
        "must not open a push with a tank in our half"


def test_holds_elixir_below_the_push_threshold():
    st = board([GIANT, KNIGHT, ARCHERS, ARROWS], elixir=PUSH_AT - 2.0)
    assert act(st) == NOOP, "no threat and not full: bank it"


def test_attacks_the_weaker_tower_lane():
    st = board([GIANT, KNIGHT, ARCHERS, ARROWS], elixir=ELIXIR_MAX)
    st.enemy_towers = [0.4, 1.0, 1.0]       # left is nearly dead
    left = chosen(st)
    st.enemy_towers = [1.0, 0.4, 1.0]
    right = chosen(st)
    assert left is not None and right is not None
    assert left[1] < right[1], "push the lane that is already damaged"


# ------------------------------------------------------------------ strength

def test_beats_a_random_policy_decisively():
    rng = np.random.default_rng(1)
    r = duel(scripted.policy, lambda s, t: random_policy(s, t, rng, p_play=0.05),
             n=60)
    assert r["ci"][0] > 0.75, f"win rate CI {r['ci']} is not convincing"


def test_beats_doing_nothing_by_three_crowns():
    r = duel(scripted.policy, lambda s, t: NOOP, n=20)
    assert r["winrate"] == 1.0
    assert r["crowns"][0] >= 2 * r["n"], "should usually three-crown a sitting duck"


def test_wilson_interval_is_sane():
    p, lo, hi = wilson(10, 20)
    assert p == 0.5 and lo < 0.5 < hi
    assert wilson(20, 20)[1] > 0.8, "20/20 should have a high lower bound"
    assert wilson(0, 0) == (0.0, 0.0, 0.0)


def test_giant_is_never_a_defensive_counter():
    from cards import BY_NAME
    from state import State, Unit
    st = State(t=60.0, own_elixir=10.0, hand=[BY_NAME["Giant"].id])
    threat = Unit(card_id=BY_NAME["Knight"].id, team=-1, x=3.0, y=20.0, hp_frac=1.0)
    assert scripted._counter_quality(BY_NAME["Giant"].id, threat, st) == 0.0


def test_arrows_beat_a_troop_on_a_goblin_swarm():
    from cards import BY_NAME
    from state import State, Unit
    gob = BY_NAME["Goblins"].id
    units = [Unit(card_id=gob, team=-1, x=3.0 + 0.5 * i, y=19.0, hp_frac=1.0) for i in range(4)]
    st = State(t=60.0, own_elixir=6.0, units=units,
               hand=[BY_NAME["Arrows"].id, BY_NAME["Minions"].id,
                     BY_NAME["Knight"].id, BY_NAME["Musketeer"].id])
    best = scripted.decide(st)
    assert best is not None and best.card_id == BY_NAME["Arrows"].id, best


def test_support_follows_our_giant():
    from cards import BY_NAME
    from state import State, Unit
    giant = Unit(card_id=BY_NAME["Giant"].id, team=+1, x=3.0, y=15.0, hp_frac=1.0)
    st = State(t=60.0, own_elixir=6.0, units=[giant],
               hand=[BY_NAME["Musketeer"].id, BY_NAME["Knight"].id,
                     BY_NAME["Archers"].id, BY_NAME["Minions"].id])
    best = scripted.decide(st)
    assert best is not None and best.why == "support the Giant", best
    assert best.y > giant.y, "support goes behind the Giant"
