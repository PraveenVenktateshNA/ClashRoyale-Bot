"""The engine behind the planner: does it do what the real game does?"""
import pytest

pytest.importorskip("clash_royale_env", reason="run ./setup_engine.sh")

import brain
from cards import BY_ID, BY_NAME
from engine import Engine, from_engine_y, to_engine_y
from state import NOOP, OpponentModel, State, Unit, decode_action


def unit(name, team, x, y, hp=1.0):
    return Unit(BY_NAME[name].id, team, x, y, hp)


def state(units, hand=("Knight", "Mini P.E.K.K.A", "Musketeer", "Archers"), elixir=7.0, t=60.0, theirs=4.0):
    return State(t=t, own_elixir=elixir, hand=[BY_NAME[h].id for h in hand], units=units,
                 enemy=OpponentModel(elixir=theirs))


def test_coordinates_round_trip():
    for y in range(32):
        assert from_engine_y(to_engine_y(y)) == pytest.approx(y)


@pytest.mark.parametrize("name,measured", [("Knight", 1.19), ("Archers", 1.17), ("Giant", 0.93),
                                           ("Mini P.E.K.K.A", 1.79)])
def test_walking_speed_matches_our_recordings(name, measured):
    e = Engine.from_state(state([unit(name, +1, 3, 24)]))
    e.advance(1)
    y0 = e.units()[0][3]
    e.advance(3)
    assert (y0 - e.units()[0][3]) / 3 == pytest.approx(measured, rel=0.07)


def test_an_unanswered_goblin_cage_costs_a_lot_of_tower():
    """sim.py said 0%. Live, one was left alone and took the tower down."""
    e = Engine.from_state(state([unit("Goblin Cage", -1, 4, 14)]))
    e.advance(45)
    assert e.towers(+1)[0] < 0.7


def test_the_perceived_position_is_what_the_engine_holds():
    st = state([unit("Giant", -1, 14, 20, 0.5), unit("Goblins", -1, 3, 10)])
    st.own_towers, st.enemy_towers = [0.5, 1.0, 1.0], [1.0, 0.0, 1.0]
    e = Engine.from_state(st)
    assert e.towers(+1) == pytest.approx([0.5, 1, 1], abs=0.01)
    assert e.towers(-1) == pytest.approx([1, 0, 1], abs=0.01)
    e.advance(0.1)
    got = {BY_ID[c].name: (t, round(x), round(y), round(h, 1)) for c, t, x, y, h in e.units()}
    assert got == {"Giant": (-1, 14, 20, 0.5), "Goblins": (-1, 3, 10, 1.0)}    # one body, not four


def test_both_sides_see_the_same_board_from_their_own_end():
    e = Engine.from_state(state([unit("Giant", +1, 3, 20)]))
    e.advance(0.1)
    a, b = e.state_for(+1).units[0], e.state_for(-1).units[0]
    assert (a.team, b.team) == (+1, -1)
    assert a.x + b.x == pytest.approx(17) and a.y + b.y == pytest.approx(31)


def test_level_makes_a_card_stronger():
    st = state([unit("Knight", -1, 3, 17)])
    weak = Engine.from_state(st, enemy_levels=[c.start_level for c in BY_ID.values()])
    strong = Engine.from_state(st, enemy_levels=[min(16, c.start_level + 6) for c in BY_ID.values()])
    for e in (weak, strong):
        e.advance(15)
    assert strong.towers(+1)[0] < weak.towers(+1)[0]


def chosen(st):
    p = brain.plan(st, budget_ms=1e9)
    d = decode_action(p.action)
    return (None, None, None) if d is None else (BY_ID[d[0]].name, d[1], d[2])


def test_arrows_answer_a_goblin_swarm():
    """Goblins and Spear Goblins together, 4 elixir: Arrows, not Minions."""
    pack = [unit("Goblins", -1, 3 + 0.6 * i, 19) for i in range(4)]
    pack += [unit("Spear Goblins", -1, 3 + 0.6 * i, 17) for i in range(3)]
    assert chosen(state(pack, ("Arrows", "Giant", "Fireball", "Minions"), elixir=4))[0] == "Arrows"


def test_a_giant_push_is_answered_in_its_own_lane():
    card, x, _ = chosen(state([unit("Giant", -1, 14, 18), unit("Musketeer", -1, 14, 14)]))
    assert card in ("Mini P.E.K.K.A", "Knight", "Musketeer", "Archers") and x >= 7


def test_no_spell_on_an_empty_board():
    p = brain.plan(state([], ("Arrows", "Fireball", "Giant", "Knight"), elixir=10), budget_ms=1e9)
    assert p.action == NOOP or decode_action(p.action)[0] not in (BY_NAME["Arrows"].id, BY_NAME["Fireball"].id)


def test_a_guessed_hand_leaves_out_what_they_just_played():
    import numpy as np
    st = state([])
    just = [BY_NAME[n].id for n in ("Valkyrie", "Bomber", "Tombstone", "Giant")]
    for i, c in enumerate(just):
        st.enemy.observe_play(float(i), c)
    for seed in range(20):
        deck, hand = brain.sample_enemy(st, np.random.default_rng(seed))
        assert len(set(deck)) == 8 and set(just) <= set(deck) and not set(just) & set(hand)


# ---------------------------------------------------------- game plans (2026-12-22)
DECK_HAND = ("Giant", "Knight", "Archers", "Arrows")


def test_saves_elixir_for_a_giant_push_when_nothing_is_coming():
    p = brain.plan(state([], hand=DECK_HAND, elixir=6.0), budget_ms=1e9)
    assert p.action == NOOP


def test_starts_a_giant_push_from_the_back_with_enough_elixir():
    p = brain.plan(state([], hand=DECK_HAND, elixir=9.0), budget_ms=1e9)
    card, x, y = decode_action(p.action)
    assert BY_ID[card].name == "Giant" and y >= 24, p.why


def test_supports_a_walking_giant():
    st = state([unit("Giant", +1, 3, 18)], hand=("Musketeer", "Knight", "Arrows", "Fireball"), elixir=6.0)
    p = brain.plan(st, budget_ms=1e9)
    card, x, y = decode_action(p.action)
    assert BY_ID[card].name in ("Musketeer", "Knight") and x <= 6, p.why


def test_does_not_arrow_a_lone_mini_pekka():
    st = state([unit("Mini P.E.K.K.A", -1, 13, 21)], hand=("Arrows", "Fireball", "Giant", "Archers"), elixir=7.0)
    p = brain.plan(st, budget_ms=1e9)
    assert p.action == NOOP or BY_ID[decode_action(p.action)[0]].name not in ("Arrows", "Fireball"), p.why


def test_spell_worth_counts_a_swarm_not_a_single_tank():
    st = state([unit("Goblins", -1, 4, 18), unit("Goblins", -1, 4.5, 18.5), unit("Goblins", -1, 3.5, 18.5)],
               hand=("Arrows", "Fireball", "Giant", "Archers"))
    arrows = BY_NAME["Arrows"].id
    assert brain.spell_worth(st, arrows, 4, 18) >= brain.SPELL_TRADE * 3
    st.units = [unit("Mini P.E.K.K.A", -1, 4, 18)]
    assert brain.spell_worth(st, arrows, 4, 18) < brain.SPELL_TRADE * 3
