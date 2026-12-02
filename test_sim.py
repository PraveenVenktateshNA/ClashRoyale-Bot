"""Mechanic tests for the simulator.

These check *rules*, not balance. If the numbers in cards.py are off, these
still pass -- that is deliberate, since the numbers get recalibrated in Phase
2.5 and tests pinned to them would just break. What must never break is
"Giant ignores troops" or "ground units cannot hit Minions".
"""

import numpy as np
import pytest

from cards import BY_NAME, COSTS, TRAINING_CAMP_DECK
from sim import TICK, Deck, Sim, play_match, random_policy
from state import ARENA_H, DEPLOY_DELAY, ELIXIR_MAX, NOOP, encode_action

KNIGHT = BY_NAME["Knight"].id
GIANT = BY_NAME["Giant"].id
MINIONS = BY_NAME["Minions"].id
ARCHERS = BY_NAME["Archers"].id
ARROWS = BY_NAME["Arrows"].id
FIREBALL = BY_NAME["Fireball"].id
MUSKETEER = BY_NAME["Musketeer"].id


def run(sim, seconds):
    for _ in range(round(seconds / TICK)):
        sim.step()


def deploy(sim, team, card_id, x, y, elixir=ELIXIR_MAX):
    """Force a card into hand and pay for it, so a test can set up a board
    without fighting the deck cycle."""
    side = sim.sides[team]
    side.elixir = elixir
    if card_id not in side.deck.hand:
        side.deck.hand[0] = card_id
    assert sim.apply(team, encode_action(card_id, x, y)), "deploy was illegal"


# ------------------------------------------------------------------ deck

def test_deck_cycle_is_fixed_and_eight_long():
    d = Deck(list(TRAINING_CAMP_DECK))
    assert len(d.hand) == 4 and len(d.queue) == 4
    first = d.hand[0]
    nxt = d.next_card
    d.play(first)
    assert nxt in d.hand, "the queued card is drawn into the empty slot"
    assert d.queue[-1] == first, "the played card goes to the back"
    assert sorted(d.hand + d.queue) == sorted(TRAINING_CAMP_DECK)


def test_playing_a_card_not_in_hand_is_an_error():
    d = Deck(list(TRAINING_CAMP_DECK))
    with pytest.raises(ValueError):
        d.play(d.queue[-1])


def test_full_cycle_returns_the_same_card():
    """Emptying the hand twice plays all 8 cards exactly once. Note this only
    holds if you play every slot -- spamming one slot cycles a sub-loop, which
    is the real 'cycle trap' players fall into."""
    d = Deck(list(TRAINING_CAMP_DECK))
    played = []
    for _ in range(2):
        for card in list(d.hand):
            played.append(card)
            d.play(card)
    assert len(set(played)) == 8, f"expected all 8, got {sorted(set(played))}"
    assert sorted(d.hand + d.queue) == sorted(TRAINING_CAMP_DECK)


def test_spamming_one_slot_cycles_a_subset():
    d = Deck(list(TRAINING_CAMP_DECK))
    played = [d.hand[0]]
    for _ in range(7):
        d.play(d.hand[0])
        played.append(d.hand[0])
    assert len(set(played)) < 8, "one slot cannot reach the whole deck"


# ------------------------------------------------------------------ elixir

def test_elixir_costs_are_charged_and_capped():
    sim = Sim()
    sim.sides[+1].elixir = ELIXIR_MAX
    before = sim.sides[+1].elixir
    deploy(sim, +1, KNIGHT, 9, 25)
    assert sim.sides[+1].elixir == before - COSTS[KNIGHT]

    sim.sides[+1].elixir = ELIXIR_MAX
    run(sim, 10.0)
    assert sim.sides[+1].elixir == ELIXIR_MAX, "must not exceed 10"


def test_cannot_deploy_without_elixir():
    sim = Sim()
    sim.sides[+1].elixir = 0.0
    if GIANT not in sim.sides[+1].deck.hand:
        sim.sides[+1].deck.hand[0] = GIANT
    assert not sim.apply(+1, encode_action(GIANT, 9, 25)), "should be refused"


def test_illegal_tile_is_refused():
    sim = Sim()
    sim.sides[+1].elixir = ELIXIR_MAX
    if KNIGHT not in sim.sides[+1].deck.hand:
        sim.sides[+1].deck.hand[0] = KNIGHT
    assert not sim.apply(+1, encode_action(KNIGHT, 9, 2)), "enemy half"


# ------------------------------------------------------------------ deploy

def test_deploy_delay_is_real():
    sim = Sim()
    deploy(sim, +1, KNIGHT, 9, 25)
    run(sim, DEPLOY_DELAY * 0.5)
    assert not sim.state_for(+1).units, "unit must not appear instantly"
    run(sim, DEPLOY_DELAY)
    assert len(sim.state_for(+1).units) == 1


def test_multi_unit_cards_spawn_their_whole_squad():
    sim = Sim()
    deploy(sim, +1, MINIONS, 9, 25)
    run(sim, DEPLOY_DELAY + 0.2)
    assert len(sim.state_for(+1).units) == BY_NAME["Minions"].count


def test_tiles_are_in_the_acting_sides_own_frame():
    """Both players see themselves at the bottom. A y=25 deploy must land
    near each player's OWN towers, not at the same world position."""
    sim = Sim()
    deploy(sim, +1, KNIGHT, 9, 25)
    deploy(sim, -1, MUSKETEER, 9, 25)
    run(sim, DEPLOY_DELAY + 0.2)
    ours = [e for e in sim.entities if e.team == +1 and not e.is_tower]
    theirs = [e for e in sim.entities if e.team == -1 and not e.is_tower]
    assert ours and theirs
    assert ours[0].y > ARENA_H / 2, "we are at the bottom"
    assert theirs[0].y < ARENA_H / 2, "they are at the top"
    # In their own readout, THEIR unit sits at the bottom and OURS at the top.
    their_view = sim.state_for(-1).units
    mine = next(u for u in their_view if u.team == -1)    # ours, from their side
    theirs = next(u for u in their_view if u.team == +1)
    assert theirs.y > ARENA_H / 2, "their own musketeer is at their bottom"
    assert mine.y < ARENA_H / 2, "our knight shows at their top"


# ------------------------------------------------------------------ combat

def test_ground_units_cannot_hit_air():
    sim = Sim()
    deploy(sim, +1, KNIGHT, 9, 17)      # both just behind their own bridge,
    deploy(sim, -1, MINIONS, 9, 17)     # so they close and meet mid-river
    run(sim, DEPLOY_DELAY + 4.0)        # short: 3 minions kill a knight in ~6s
    knight = next(e for e in sim.entities if e.card_id == KNIGHT)
    minions = [e for e in sim.entities if e.card_id == MINIONS]
    assert minions, "minions should still be alive"
    assert knight.target is None or not knight.target.is_air
    assert knight.hp < knight.max_hp, "minions should be hitting the knight"
    assert all(m.hp == m.max_hp for m in minions), "knight cannot reach air"


def test_anti_air_units_can_hit_air():
    sim = Sim()
    deploy(sim, +1, ARCHERS, 9, 17)
    deploy(sim, -1, MINIONS, 9, 17)
    run(sim, DEPLOY_DELAY + 3.0)        # before our tower can join in
    minions = [e for e in sim.entities if e.card_id == MINIONS]
    hurt = [m for m in minions if m.hp < m.max_hp]
    assert len(minions) < BY_NAME["Minions"].count or hurt, "archers shoot air"


def test_giant_ignores_troops_and_walks_to_the_tower():
    sim = Sim()
    deploy(sim, +1, GIANT, 3, 17)
    deploy(sim, -1, KNIGHT, 3, 17)
    run(sim, DEPLOY_DELAY + 10.0)
    giant = next(e for e in sim.entities if e.card_id == GIANT)
    knight = next(e for e in sim.entities if e.card_id == KNIGHT)
    assert giant.target is None or giant.target.is_building, \
        "Giant must only ever target buildings"
    assert knight.hp == knight.max_hp, "Giant does not retaliate"
    assert giant.hp < giant.max_hp, "but it does take the hits"


def test_units_walk_towards_the_enemy_and_cross_at_a_bridge():
    sim = Sim()
    deploy(sim, +1, KNIGHT, 9, 25)
    run(sim, DEPLOY_DELAY + 0.1)
    k = next(e for e in sim.entities if e.card_id == KNIGHT)
    y0, x0 = k.y, k.x
    run(sim, 6.0)
    assert k.y < y0, "must advance up the board"
    assert abs(k.x - 14.0) < abs(x0 - 14.0), "funnels toward the right bridge"


def test_towers_shoot_back():
    sim = Sim()
    deploy(sim, +1, KNIGHT, 3, 20)
    run(sim, DEPLOY_DELAY + 20.0)
    knight = [e for e in sim.entities if e.card_id == KNIGHT]
    assert not knight or knight[0].hp < knight[0].max_hp, \
        "a lone knight walking in must get shot"


def test_tower_damage_accumulates_and_scores_a_crown():
    sim = Sim()
    tower = next(t for t in sim.towers(-1) if t.tower_idx == 0)
    tower.hp = 1.0
    deploy(sim, +1, GIANT, int(tower.x), 20)
    run(sim, DEPLOY_DELAY + 30.0)
    assert not tower.alive, "giant should finish a 1 HP tower"
    assert sim.sides[+1].crowns >= 1


# ------------------------------------------------------------------ spells

def test_spells_damage_units_in_radius_only():
    sim = Sim()
    deploy(sim, -1, MINIONS, 9, 20)
    run(sim, DEPLOY_DELAY + 0.2)
    near = [e for e in sim.entities if e.card_id == MINIONS]
    hp_before = [m.hp for m in near]
    assert near, "minions should be on the field"

    # Spells are cast in our own frame; their units sit high on our view.
    deploy(sim, +1, ARROWS, int(near[0].x), int(near[0].y))
    run(sim, DEPLOY_DELAY + 0.2)
    survivors = [e for e in sim.entities if e.card_id == MINIONS]
    assert len(survivors) < len(near) or \
        all(s.hp < hp for s, hp in zip(survivors, hp_before)), \
        "arrows must hurt minions"


def test_spells_hit_towers_for_reduced_damage():
    sim = Sim()
    tower = next(t for t in sim.towers(-1) if t.tower_idx == 0)
    # Player +1's own frame IS the world frame, so the tower's y is used as is.
    deploy(sim, +1, FIREBALL, int(tower.x), int(tower.y))
    run(sim, DEPLOY_DELAY + 0.2)
    from cards import damage
    full = damage(FIREBALL, sim.sides[+1].levels[FIREBALL])
    dealt = tower.max_hp - tower.hp
    assert 0 < dealt < full, f"tower damage {dealt} should be reduced from {full}"


def test_spells_may_be_cast_anywhere_troops_may_not():
    sim = Sim()
    sim.sides[+1].elixir = ELIXIR_MAX
    sim.sides[+1].deck.hand = [ARROWS, KNIGHT, GIANT, MINIONS]
    mask = sim.state_for(+1).action_mask()
    assert mask[encode_action(ARROWS, 9, 2)], "arrows reach the enemy half"
    assert not mask[encode_action(KNIGHT, 9, 2)]


# ------------------------------------------------------------------ match

def test_match_ends_and_reports_a_result():
    res, c1, c2, dur = play_match(lambda s, t: NOOP, lambda s, t: NOOP, seed=1)
    assert res in (-1, 0, 1)
    assert dur >= 180.0, "an empty match runs the full clock"
    assert (c1, c2) == (0, 0), "nobody played anything"


def test_match_is_deterministic_for_a_seed():
    rng_a, rng_b = np.random.default_rng(3), np.random.default_rng(3)
    a = play_match(lambda s, t: random_policy(s, t, rng_a),
                   lambda s, t: random_policy(s, t, rng_a), seed=5)
    b = play_match(lambda s, t: random_policy(s, t, rng_b),
                   lambda s, t: random_policy(s, t, rng_b), seed=5)
    assert a == b


def test_state_readout_matches_the_perception_contract():
    sim = Sim()
    deploy(sim, +1, KNIGHT, 9, 25)
    run(sim, DEPLOY_DELAY + 1.0)
    st = sim.state_for(+1)
    sp, vec = st.to_tensor()
    from state import SPATIAL_SHAPE, N_VEC
    assert sp.shape == SPATIAL_SHAPE and vec.shape == (N_VEC,)
    assert sp[KNIGHT].sum() > 0, "our knight reads positive"
    assert st.units[0].team == +1


def test_opponent_model_sees_what_we_play():
    sim = Sim()
    deploy(sim, +1, GIANT, 9, 25)
    enemy_view = sim.state_for(-1)
    assert GIANT in enemy_view.enemy.cards_seen, "they watched us play it"
    assert enemy_view.enemy.elixir < ELIXIR_MAX


def test_random_policy_only_emits_legal_actions():
    rng = np.random.default_rng(11)
    sim = Sim()
    for _ in range(400):
        a1 = random_policy(sim, +1, rng, p_play=0.5)
        a2 = random_policy(sim, -1, rng, p_play=0.5)
        assert sim.step(a1, a2), "random policy produced an illegal action"


def test_throughput_is_fast_enough_for_rl():
    """RL needs ~1e5+ matches. At 100x realtime a match is under 2 seconds,
    which keeps a training run in hours rather than weeks."""
    import time
    rng = np.random.default_rng(0)
    pol = lambda s, t: random_policy(s, t, rng)
    t0 = time.perf_counter()
    play_match(pol, pol, seed=0)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"a match took {elapsed:.2f}s -- too slow for RL"


# ------------------------------------------------- deck shuffling (match variety)

def test_seeds_produce_different_matches():
    """Before the deck was shuffled, `seed` reached nothing but random_policy,
    so two deterministic policies replayed ONE identical match for every seed
    -- and n "matches" were 1 match reported n times, with a meaningless
    confidence interval. This is the test that would have caught it."""
    import scripted
    margins = set()
    for seed in range(6):
        sim = Sim(seed=seed)
        while not sim.over:
            sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))
        margins.add(round(sum(t.hp_frac for t in sim.towers(+1))
                          - sum(t.hp_frac for t in sim.towers(-1)), 6))
    assert len(margins) > 1, "every seed gave the identical match"


def test_shuffle_changes_the_opening_hand():
    hands = {tuple(Sim(seed=s).sides[+1].deck.hand) for s in range(8)}
    assert len(hands) > 1


def test_both_sides_are_shuffled_independently():
    sim = Sim(seed=0)
    assert sim.sides[+1].deck.hand != sim.sides[-1].deck.hand


def test_shuffle_false_pins_the_deck_order():
    for s in range(3):
        sim = Sim(seed=s, shuffle=False)
        assert sim.sides[+1].deck.hand == TRAINING_CAMP_DECK[:4]
        assert sim.sides[+1].deck.queue == TRAINING_CAMP_DECK[4:]


def test_a_seed_still_reproduces_its_match_exactly():
    """Shuffling must not cost reproducibility: one seed, one match."""
    import scripted
    def run(seed):
        sim = Sim(seed=seed)
        while not sim.over:
            sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))
        return sim.result()[:3], round(sum(t.hp_frac for t in sim.towers(+1)), 9)
    assert run(11) == run(11)


def test_shuffle_keeps_all_eight_cards_exactly_once():
    for s in range(6):
        d = Sim(seed=s).sides[+1].deck
        assert sorted(d.hand + d.queue) == sorted(TRAINING_CAMP_DECK)


# ------------------------------------------------- State -> Sim (live play)

def _midgame(seed=4, seconds=40.0):
    import scripted
    sim = Sim(seed=seed)
    # Run on past `seconds` until both teams have units on the field, so a
    # round trip has something to compare rather than an empty board.
    while not sim.over and (sim.t < seconds or
                            len({u.team for u in sim.state_for(+1).units}) < 2):
        sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))
    assert not sim.over
    return sim


def test_from_state_round_trips_the_board():
    """The planner on the phone thinks from Sim.from_state(perceived State).
    Rebuilt from a sim's own State, it must see the same board."""
    sim = _midgame()
    st = sim.state_for(+1)
    st2 = Sim.from_state(st, deck=sim.sides[+1].deck.cards).state_for(+1)
    assert st2.t == pytest.approx(st.t)
    assert st2.own_elixir == pytest.approx(st.own_elixir)
    assert st2.hand == st.hand
    assert st2.own_towers == pytest.approx(st.own_towers)
    assert st2.enemy_towers == pytest.approx(st.enemy_towers)
    key = lambda u: (u.team, u.card_id, round(u.x, 3), round(u.y, 3))
    assert len(st2.units) == len(st.units) > 0
    for a, b in zip(sorted(st.units, key=key), sorted(st2.units, key=key)):
        assert key(a) == key(b)
        assert a.hp_frac == pytest.approx(b.hp_frac)


def test_from_state_keeps_destroyed_towers_destroyed():
    st = Sim(seed=0).state_for(+1)
    st.enemy_towers = [0.0, 0.6, 1.0]
    sim = Sim.from_state(st)
    assert sim.sides[+1].crowns == 1
    assert [t.alive for t in sorted(sim.towers(-1), key=lambda t: t.tower_idx)] \
        == [False, True, True]


def test_from_state_uses_the_real_king_level():
    from cards import tower_hp
    st = Sim(seed=0).state_for(+1)
    st.king_level = 2
    kings = [t for t in Sim.from_state(st).towers(+1) if t.is_king]
    assert kings[0].max_hp == tower_hp(2, king=True)


def test_from_state_tolerates_unrecognised_hand_slots():
    """Before every card has a template, perception sees fewer than 4."""
    st = Sim(seed=0, shuffle=False).state_for(+1)
    st.hand = st.hand[:2]
    sim = Sim.from_state(st)
    assert sim.sides[+1].deck.hand == st.hand
    assert len(sim.sides[+1].deck.queue) == 6


def test_planner_runs_on_a_rebuilt_sim():
    import plan
    sim = _midgame()
    p = plan.plan(Sim.from_state(sim.state_for(+1),
                                 deck=sim.sides[+1].deck.cards), +1)
    assert p is None or p.action in sim.state_for(+1).action_mask().nonzero()[0]
