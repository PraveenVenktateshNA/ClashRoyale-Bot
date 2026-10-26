r"""Hand-written Clash Royale bot for the Arena 1 card set.

This is Track A of the roadmap: no learning at all. It is three things at once.

  1. The thing that actually crosses Arena 1. At 0-399 trophies, opponents are
     new players and other bots; competent elixir discipline plus "answer the
     threat with the cheapest counter" is genuinely enough.
  2. The baseline the RL agent has to beat. A learned policy that cannot beat
     a few hundred lines of if/else has not learned anything.
  3. The sparring partner for self-play, so PPO has a real opponent from step
     one instead of flailing against a random policy.

Structure: rather than an if/else chain, every affordable card proposes a few
candidate placements, each candidate is scored, and the best one is played if
it clears a threshold. That makes the bot's reasoning inspectable -- you can
ask it why it played something -- and makes adding a rule a local change.
"""

from dataclasses import dataclass

import numpy as np

from cards import BY_ID, COSTS, IS_BUILDING, IS_SPELL, damage, max_hp
from state import (ARENA_H, ARENA_W, ELIXIR_MAX, NOOP, OWN_HALF_MIN_Y, State,
                   encode_action)
from sim import SPELL_RADIUS

# Tunables. These are the bot's "personality" and the obvious thing to sweep
# once it can be measured against itself.
RESERVE = 4.0           # elixir kept back when there is nothing to answer
PUSH_AT = 9.0           # start a push when this full and the lane is clear
SPELL_MIN_UNITS = 2     # don't waste a spell on one target...
SPELL_MIN_VALUE = 0.9   # ...unless it kills enough of one
PLAY_THRESHOLD = 0.35   # below this score, hold elixir instead
BRIDGE_X = (3, 14)
MY_TOWER_Y = 25
DEFEND_LINE = 16        # enemy units past this (in our frame) are on our half


@dataclass
class Candidate:
    card_id: int
    x: int
    y: int
    score: float
    why: str

    @property
    def action(self) -> int:
        return encode_action(self.card_id, self.x, self.y)


def _enemies(st: State):
    return [u for u in st.units if u.team == -1]


def _allies(st: State):
    return [u for u in st.units if u.team == +1]


def _threat_weight(u, st: State) -> float:
    """How urgent is this enemy unit? Deeper into our half and healthier is
    worse; a tank is worse than a spear goblin.

    Note: `st.units` holds INDIVIDUAL units, so this must not multiply by the
    card's spawn count -- three spear goblins already appear as three entries.
    Doing so made one spear goblin outrank a Giant.
    """
    depth = max(0.0, (u.y - DEFEND_LINE) / (ARENA_H - DEFEND_LINE))
    bulk = max_hp(u.card_id, u.level) / 2000.0
    return (0.3 + depth) * (0.5 + bulk) * max(0.15, u.hp_frac)


def biggest_threat(st: State):
    enemies = [u for u in _enemies(st) if u.y > DEFEND_LINE - 4]
    if not enemies:
        return None
    return max(enemies, key=lambda u: _threat_weight(u, st))


def _counter_quality(card_id: int, threat, st: State) -> float:
    """Does this card actually answer that unit? This is the heart of the bot
    and the part a data-derived counter table later replaces (ROADMAP Phase 2,
    the Kaggle battle logs)."""
    card, tcard = BY_ID[card_id], BY_ID[threat.card_id]
    if tcard.is_air and not card.hits_air:
        return 0.0                      # cannot touch it at all
    q = 0.5
    if tcard.is_air and card.hits_air:
        q += 0.35
    # Swarms want splash; tanks want single-target burst.
    threat_hp = max_hp(threat.card_id, threat.level) * threat.hp_frac
    if tcard.count >= 3:
        q += 0.45 if IS_SPELL[card_id] else 0.0
        q -= 0.15 if card.range_tiles <= 1.0 and not IS_SPELL[card_id] else 0.0
    if threat_hp > 1200 and not IS_SPELL[card_id]:
        dps = damage(card_id, st.own_levels[card_id]) / max(card.hit_speed, 0.1)
        q += min(0.5, dps / 400.0)      # Mini P.E.K.K.A shines here
    if tcard.name == "Giant" and IS_BUILDING[card_id]:
        # A building distracts a Giant for its whole lifetime: great value.
        q += 0.4
    # Prefer not to answer a 2-elixir unit with a 5-elixir one.
    q -= 0.06 * max(0, COSTS[card_id] - COSTS[threat.card_id])
    return max(0.0, q)


def _spell_value(st: State, card_id: int):
    """Best tile for a spell, and how much it is worth there. Value counts
    units it would kill outright plus partial damage, so Arrows on three spear
    goblins scores high and Fireball on one knight scores low."""
    enemies = _enemies(st)
    if not enemies:
        return None, 0.0
    dmg = damage(card_id, st.own_levels[card_id])
    best, best_val = None, 0.0
    for u in enemies:                   # candidate centres: on each enemy
        cx, cy = int(round(u.x)), int(round(u.y))
        hit = [o for o in enemies
               if np.hypot(o.x - cx, o.y - cy) <= SPELL_RADIUS]
        if len(hit) < SPELL_MIN_UNITS:
            continue
        val = 0.0
        for o in hit:
            hp = max_hp(o.card_id, o.level) * o.hp_frac
            val += 1.0 if dmg >= hp else 0.55 * dmg / max(hp, 1.0)
            val += 0.25 * _threat_weight(o, st)
        if val > best_val:
            best, best_val = (cx, cy), val
    return best, best_val


def _defensive_tiles(card_id: int, threat, st: State):
    """Where to drop a counter. Ranged units go further back so they shoot
    from behind the tank; melee goes right on top of it."""
    card = BY_ID[card_id]
    x = int(np.clip(round(threat.x), 1, ARENA_W - 2))
    if IS_BUILDING[card_id]:
        # Centre-ish, in front of the tower, to pull the push off the lane.
        return [(int(np.clip(x + (2 if x < ARENA_W / 2 else -2), 1, ARENA_W - 2)),
                 max(OWN_HALF_MIN_Y, MY_TOWER_Y - 4))]
    back = 4 if card.range_tiles >= 4.0 else 1
    y = int(np.clip(round(threat.y) + back, OWN_HALF_MIN_Y, ARENA_H - 2))
    tiles = [(x, y)]
    if card.range_tiles >= 4.0:         # a second, safer option
        tiles.append((x, int(np.clip(y + 2, OWN_HALF_MIN_Y, ARENA_H - 2))))
    return tiles


def _push_tiles(card_id: int, st: State):
    """Offence: tanks at the bridge, support behind them, in the lane whose
    enemy tower is already weakest."""
    card = BY_ID[card_id]
    weakest = 0 if st.enemy_towers[0] <= st.enemy_towers[1] else 1
    bx = BRIDGE_X[weakest]
    if IS_BUILDING[card_id]:
        return [(bx, max(OWN_HALF_MIN_Y, MY_TOWER_Y - 3))]
    if card.name == "Giant":
        return [(bx, OWN_HALF_MIN_Y)]
    tank = next((u for u in _allies(st) if BY_ID[u.card_id].name == "Giant"),
                None)
    if tank is not None:                # follow the tank
        return [(int(np.clip(round(tank.x), 1, ARENA_W - 2)),
                 int(np.clip(round(tank.y) + 3, OWN_HALF_MIN_Y, ARENA_H - 2)))]
    return [(bx, OWN_HALF_MIN_Y)]


def candidates(st: State):
    """Every placement the bot is willing to consider this tick, scored."""
    out = []
    threat = biggest_threat(st)
    urgency = _threat_weight(threat, st) if threat is not None else 0.0
    mask = st.action_mask()
    pushing = (st.own_elixir >= PUSH_AT and urgency < 0.25)

    for card_id in set(st.hand):
        if COSTS[card_id] > st.own_elixir:
            continue
        spare = st.own_elixir - COSTS[card_id]

        if IS_SPELL[card_id]:
            tile, value = _spell_value(st, card_id)
            if tile is not None and value >= SPELL_MIN_VALUE:
                out.append(Candidate(card_id, tile[0], tile[1],
                                     0.45 + 0.3 * min(value, 3.0),
                                     f"spell value {value:.1f}"))
            continue

        if threat is not None:
            q = _counter_quality(card_id, threat, st)
            if q > 0:
                for (x, y) in _defensive_tiles(card_id, threat, st):
                    score = q * (0.5 + urgency)
                    if spare < 0.5:
                        score -= 0.1    # tapping out on defence is risky
                    out.append(Candidate(card_id, x, y, score,
                                         f"counter {BY_ID[threat.card_id].name} "
                                         f"(q={q:.2f}, urg={urgency:.2f})"))

        if pushing:
            for (x, y) in _push_tiles(card_id, st):
                score = 0.4 + 0.05 * COSTS[card_id]   # commit the big stuff
                if BY_ID[card_id].name == "Giant":
                    score += 0.25
                if spare < RESERVE:
                    score -= 0.2
                out.append(Candidate(card_id, x, y, score, "push"))

    return [c for c in out if mask[c.action]]


def decide(st: State):
    """-> the chosen Candidate, or None to hold. Split out from `act` so the
    replay viewer can show *why* the bot did something, not just what."""
    best = max(candidates(st), key=lambda c: c.score, default=None)
    if best is None or best.score < PLAY_THRESHOLD:
        return None
    return best


def act(st: State, explain: bool = False):
    """-> action index. The scripted policy's whole decision."""
    best = decide(st)
    if best is None:
        if explain:
            print(f"t={st.t:5.1f} hold ({st.own_elixir:.1f} elixir)")
        return NOOP
    if explain:
        print(f"t={st.t:5.1f} play {BY_ID[best.card_id].name:14s} "
              f"@({best.x:2d},{best.y:2d}) score={best.score:.2f}  {best.why}")
    return best.action


def policy(sim, team: int, explain: bool = False) -> int:
    return act(sim.state_for(team), explain=explain)
