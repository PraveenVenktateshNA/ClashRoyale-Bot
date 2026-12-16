"""Checks on the state layer. Run: python -m pytest test_state.py -q

These are rule tests, not strategy tests. If one of these breaks, every
downstream component is silently wrong, so they are worth having from day one.
"""

import numpy as np

import pytest

from cards import (BY_NAME, CARDS, COSTS, MAX_LEVEL, N_CARDS, START_LEVELS,
                   STARTING_LEVEL, TRAINING_CAMP_DECK, Rarity, damage, max_hp,
                   scale, tower_hp)
from state import (ARENA_H, ARENA_W, ELIXIR_MAX, NOOP, N_ACTIONS, N_VEC,
                   OWN_HALF_MIN_Y, RIVER_ROWS, SPATIAL_SHAPE, VEC,
                   OpponentModel, State, Unit, decode_action, encode_action,
                   elixir_rate, initial_state)


def test_action_codec_roundtrips():
    for a in (0, 1, 500, N_ACTIONS - 2):
        card_id, x, y = decode_action(a)
        assert encode_action(card_id, x, y) == a
    assert decode_action(NOOP) is None


def test_tensor_shapes_are_fixed():
    sp, v = initial_state().to_tensor()
    assert sp.shape == SPATIAL_SHAPE and sp.dtype == np.float32
    assert v.shape == (N_VEC,) and v.dtype == np.float32


def test_units_sign_by_team():
    s = initial_state()
    knight = BY_NAME["Knight"].id
    s.units = [Unit(knight, +1, 5, 20, 1.0), Unit(knight, -1, 5, 10, 0.25)]
    sp, _ = s.to_tensor()
    assert sp[knight, 20, 5] == 1.0
    assert sp[knight, 10, 5] == -0.25


# ------------------------------------------------------------------ cards

def test_first_twelve_ids_never_move_and_the_rest_follow():
    """Logs, templates and labels refer to ids 0-11."""
    expected = {
        # Training Camp
        "Knight", "Archers", "Arrows", "Giant", "Musketeer", "Mini P.E.K.K.A",
        "Fireball", "Minions",
        # Goblin Stadium
        "Spear Goblins", "Goblins", "Goblin Hut", "Goblin Cage",
    }
    assert {c.name for c in CARDS[:12]} == expected
    assert CARDS[0].name == "Knight" and CARDS[11].name == "Goblin Cage"
    assert N_CARDS == 121 and len({c.name for c in CARDS}) == 121
    assert [c.id for c in CARDS] == list(range(121))
    assert len({c.engine_id for c in CARDS}) == 121
    assert len(TRAINING_CAMP_DECK) == 8, "training camp alone is a legal deck"
    assert all(CARDS[c].arena == 0 for c in TRAINING_CAMP_DECK)


def test_rarity_starting_levels():
    assert STARTING_LEVEL[Rarity.COMMON] == 1
    assert STARTING_LEVEL[Rarity.RARE] == 3
    assert STARTING_LEVEL[Rarity.EPIC] == 6
    assert STARTING_LEVEL[Rarity.LEGENDARY] == 9
    assert STARTING_LEVEL[Rarity.CHAMPION] == 11
    assert BY_NAME["Knight"].start_level == 1, "common"
    assert BY_NAME["Giant"].start_level == 3, "rare"


def test_scaling_is_measured_from_the_cards_own_start_level():
    assert scale(100, 1, start_level=1) == 100
    assert scale(100, 2, start_level=1) == 110
    assert scale(100, 3, start_level=3) == 100, "a rare at 3 is AT its base"
    assert scale(100, 4, start_level=3) == 110
    # A rare at 3 and a common at 1 with the same base are equally strong.
    assert scale(100, 3, 3) == scale(100, 1, 1)
    with pytest.raises(ValueError):
        scale(100, MAX_LEVEL + 1, 1)
    with pytest.raises(ValueError):
        scale(100, 2, start_level=3), "below a rare's start level"


def test_base_stats_are_not_inflated_for_rares():
    giant = BY_NAME["Giant"]
    assert max_hp(giant.id) == giant.hp, "default is level 3, its base"
    assert max_hp(giant.id, 3) == giant.hp
    # The old bug: scaling a rare from level 1 added 1.1^2 = 21% at level 3.
    assert max_hp(giant.id, 11) == round(giant.hp * 1.1 ** 8), "8 steps, not 10"
    knight = BY_NAME["Knight"]
    assert max_hp(knight.id, 11) == round(knight.hp * 1.1 ** 10), "10 steps"


def test_fresh_account_uses_rarity_starting_levels():
    assert START_LEVELS == [c.start_level for c in CARDS]
    s = initial_state()
    for c in CARDS:
        assert s.own_levels[c.id] == c.start_level
    assert tower_hp(1) == 1400


def test_upgrades_add_steps_to_every_card():
    s = initial_state(upgrades=2)
    assert s.own_levels[BY_NAME["Knight"].id] == 3, "common 1 -> 3"
    assert s.own_levels[BY_NAME["Giant"].id] == 5, "rare 3 -> 5"
    assert max(initial_state(upgrades=99).own_levels) == MAX_LEVEL, "clamped"


def test_unit_hp_uses_its_own_level():
    knight = BY_NAME["Knight"].id
    low = Unit(knight, +1, 5, 20, hp_frac=1.0)                # start level
    high = Unit(knight, -1, 5, 10, hp_frac=1.0, level=3)
    assert low.hp == max_hp(knight)
    assert high.hp == pytest.approx(max_hp(knight) * 1.1 ** 2, rel=1e-3)
    half = Unit(knight, +1, 5, 20, hp_frac=0.5)
    assert half.hp == pytest.approx(low.hp / 2)


def test_unseen_enemy_card_falls_back_to_its_start_level():
    o = OpponentModel()
    assert o.level_of(BY_NAME["Giant"].id) == 3, "rare, not 1"
    assert o.level_of(BY_NAME["Knight"].id) == 1


def test_level_features_compare_upgrade_steps_not_raw_numbers():
    lo, _ = VEC["level_edge"]
    s = initial_state()
    assert s.to_tensor()[1][lo] == pytest.approx(0.5), "even is neutral"

    # Raw-number comparison would call a level-3 rare an advantage over a
    # level-1 common. Steps-above-start correctly calls this even.
    own_lo, own_hi = VEC["own_levels"]
    v = s.to_tensor()[1]
    assert np.allclose(v[own_lo:own_hi], 0.0), "fresh account = zero upgrades"

    s.enemy.levels = {c: s.own_levels[c] + 4 for c in range(N_CARDS)}
    assert s.to_tensor()[1][lo] < 0.5, "out-levelled is a disadvantage"

    s2 = initial_state(upgrades=6)
    s2.enemy.levels = {c: l for c, l in enumerate(START_LEVELS)}
    assert s2.to_tensor()[1][lo] > 0.5


def test_cannot_afford_is_masked_out():
    s = initial_state()
    s.own_elixir = 0.0
    assert s.legal_actions().tolist() == [NOOP], "broke with zero elixir"
    s.own_elixir = ELIXIR_MAX
    assert len(s.legal_actions()) > 1


def test_only_cards_in_hand_are_legal():
    s = initial_state()
    s.own_elixir = ELIXIR_MAX
    mask = s.action_mask()
    for card_id in range(N_CARDS):
        lo, hi = card_id * ARENA_W * ARENA_H, (card_id + 1) * ARENA_W * ARENA_H
        in_hand = card_id in s.hand
        assert mask[lo:hi].any() == in_hand, f"card {card_id} in_hand={in_hand}"


def test_troops_confined_to_own_half_spells_are_not():
    s = initial_state(deck=[BY_NAME["Knight"].id, BY_NAME["Arrows"].id, 4, 5, 6, 7, 8, 9])
    s.own_elixir = ELIXIR_MAX
    knight, arrows = BY_NAME["Knight"].id, BY_NAME["Arrows"].id

    assert s.action_mask()[encode_action(knight, 9, ARENA_H - 2)]
    assert not s.action_mask()[encode_action(knight, 9, 2)], "knight in enemy half"
    assert not s.action_mask()[encode_action(knight, 9, RIVER_ROWS[0])], "knight in river"
    assert s.action_mask()[encode_action(arrows, 9, 2)], "arrows should reach anywhere"


def test_own_half_boundary_is_exact():
    s = initial_state()
    s.own_elixir = ELIXIR_MAX
    knight = s.hand[0]
    m = s.action_mask()
    assert not m[encode_action(knight, 9, OWN_HALF_MIN_Y - 1)]
    assert m[encode_action(knight, 9, OWN_HALF_MIN_Y)]


def test_elixir_regenerates_and_caps():
    s = initial_state()
    s.own_elixir = 0.0
    s.advance_clock(2.8)
    assert abs(s.own_elixir - 1.0) < 1e-6, s.own_elixir
    s.advance_clock(600.0)
    assert s.own_elixir == ELIXIR_MAX


def test_elixir_rate_doubles_then_triples():
    assert elixir_rate(0.0) == 1.0
    assert elixir_rate(119.0) == 1.0
    assert elixir_rate(121.0) == 2.0
    assert elixir_rate(301.0) == 3.0


def test_opponent_elixir_is_computed_not_guessed():
    o = OpponentModel(elixir=10.0)
    giant = BY_NAME["Giant"].id
    o.observe_play(t=5.0, card_id=giant)
    assert o.elixir == 10.0 - COSTS[giant]
    assert o.cards_seen == [giant]
    o.tick(2.8, rate=1.0)
    assert abs(o.elixir - (10.0 - COSTS[giant] + 1.0)) < 1e-6


def test_opponent_levels_are_observed_not_assumed():
    o = OpponentModel(elixir=10.0)
    giant = BY_NAME["Giant"].id
    assert o.level_of(giant, default=3) == 3, "unseen -> fall back to default"
    o.observe_play(t=1.0, card_id=giant, level=4)
    assert o.level_of(giant) == 4


def test_opponent_cycle_prediction_needs_full_deck():
    o = OpponentModel()
    assert o.predicted_next() == []
    for i in range(8):
        o.observe_play(t=float(i), card_id=i)
    assert len(o.predicted_next(4)) == 4, "8 cards seen -> cycle is known"


def test_opponent_affordability():
    o = OpponentModel(elixir=3.0)
    o.cards_seen = [BY_NAME["Giant"].id, BY_NAME["Goblins"].id]
    assert o.affordable() == [BY_NAME["Goblins"].id], "giant costs 5"
