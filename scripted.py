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
from sim import SPELL_RADII, SPELL_RADIUS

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
KING_X = 9
BEHIND_KING_Y = 29      # a Giant dropped here walks the whole lane: elixir to back it up
MELEE_REACH = 2.5       # a ranged unit placed closer than this to an enemy melee unit
                        # is in the fight it should be shooting into

# What each card IS. Placement and counters follow from the role, which is
# what a player means by knowing a card: a Musketeer shoots from behind, a
# Mini P.E.K.K.A hits whatever is in front of it, a Giant only wants towers.
ROLE = {
    "Giant": "tank", "Knight": "mini-tank", "Mini P.E.K.K.A": "melee-dps",
    "Musketeer": "ranged", "Archers": "ranged", "Spear Goblins": "ranged",
    "Minions": "air", "Goblins": "swarm",
    "Goblin Hut": "building", "Goblin Cage": "building",
    "Arrows": "spell", "Fireball": "spell",
}


def _role(c):
    """The same idea for every other card, read off its stats."""
    if IS_SPELL[c.id]:
        return "spell"
    if IS_BUILDING[c.id]:
        return "building"
    if c.buildings_only:
        return "tank" if max_hp(c.id, 11) >= 2500 else "melee-dps"
    if c.is_air:
        return "air"
    if c.range_tiles >= 3:
        return "ranged"
    if c.count >= 3:
        return "swarm"
    return "mini-tank" if max_hp(c.id, 11) >= 1500 else "melee-dps"


for _c in BY_ID.values():
    ROLE.setdefault(_c.name, _role(_c))

# Hard counters: (our card, their card) -> bonus on top of the generic rules.
# Arena 1 card knowledge, written down once. Negative means "don't".
COUNTER = {
    ("Mini P.E.K.K.A", "Giant"): 0.6, ("Mini P.E.K.K.A", "Knight"): 0.3,
    ("Mini P.E.K.K.A", "Mini P.E.K.K.A"): 0.2, ("Mini P.E.K.K.A", "Minions"): -1.0,
    ("Minions", "Giant"): 0.4, ("Minions", "Mini P.E.K.K.A"): 0.5,
    ("Minions", "Knight"): 0.3, ("Minions", "Goblins"): 0.2,
    ("Musketeer", "Minions"): 0.4, ("Musketeer", "Mini P.E.K.K.A"): 0.3,
    ("Musketeer", "Knight"): 0.2, ("Musketeer", "Giant"): 0.2,
    ("Archers", "Minions"): 0.4, ("Archers", "Goblins"): 0.2,
    ("Archers", "Mini P.E.K.K.A"): 0.2, ("Archers", "Spear Goblins"): 0.1,
    ("Knight", "Goblins"): 0.3, ("Knight", "Archers"): 0.3,
    ("Knight", "Musketeer"): 0.3, ("Knight", "Spear Goblins"): 0.3,
    ("Knight", "Minions"): -1.0, ("Giant", "Minions"): -1.0,
}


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
    if card.buildings_only:
        return 0.0                      # a Giant or Hog walks past troops: it cannot defend
    if tcard.is_air and not card.hits_air:
        return 0.0                      # cannot touch it at all
    q = 0.5
    if tcard.is_air and card.hits_air:
        q += 0.35
    # Swarms want splash; tanks want single-target burst.
    threat_hp = max_hp(threat.card_id, threat.level) * threat.hp_frac
    if tcard.count >= 3:
        q += 0.4 if card.splash else 0.0
        q += 0.45 if IS_SPELL[card_id] else 0.0
        q -= 0.15 if card.range_tiles <= 1.0 and not IS_SPELL[card_id] else 0.0
    if threat_hp > 1200 and not IS_SPELL[card_id]:
        dps = damage(card_id, st.own_levels[card_id]) / max(card.hit_speed, 0.1)
        q += min(0.5, dps / 400.0)      # Mini P.E.K.K.A shines here
    if card.count >= 3 and tcard.splash:
        q -= 0.3                        # a swarm into a Valkyrie or Bomber is a gift
    if tcard.buildings_only and IS_BUILDING[card_id]:
        # A building distracts a Giant for its whole lifetime: great value.
        q += 0.4
    q += COUNTER.get((card.name, tcard.name), 0.0)
    if q <= 0:
        return 0.0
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
    radius = SPELL_RADII.get(BY_ID[card_id].name, SPELL_RADIUS)
    best, best_val = None, 0.0
    for u in enemies:                   # candidate centres: on each enemy
        cx, cy = int(round(u.x)), int(round(u.y))
        hit = [o for o in enemies
               if np.hypot(o.x - cx, o.y - cy) <= radius]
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


def _is_melee(u) -> bool:
    c = BY_ID[u.card_id]
    return not c.is_air and c.range_tiles <= 1.5 and not IS_BUILDING[u.card_id]


def _safe_for_ranged(x, y, st: State) -> bool:
    """A ranged unit must not land inside an enemy melee unit's reach."""
    return all(np.hypot(u.x - x, u.y - y) >= MELEE_REACH
               for u in _enemies(st) if _is_melee(u))


def _clip_tile(x, y):
    return (int(np.clip(round(x), 1, ARENA_W - 2)),
            int(np.clip(round(y), OWN_HALF_MIN_Y, ARENA_H - 2)))


def _defensive_tiles(card_id: int, threat, st: State):
    """Where to drop a counter, by role.

    melee     right on top of the threat, slightly in front of it
    ranged    at its own range BEHIND the threat (towards our king), never
              inside a melee unit's reach -- a Musketeer next to a Mini
              P.E.K.K.A is a dead Musketeer
    building  centre-ish, in front of the tower, to pull the push off the lane
    """
    card = BY_ID[card_id]
    role = ROLE.get(card.name, "melee-dps")
    if IS_BUILDING[card_id]:
        x = int(np.clip(round(threat.x), 1, ARENA_W - 2))
        return [(int(np.clip(x + (2 if x < ARENA_W / 2 else -2), 1, ARENA_W - 2)),
                 max(OWN_HALF_MIN_Y, MY_TOWER_Y - 4))]
    if role in ("ranged",) or (role == "air" and card.range_tiles >= 2.0):
        r = max(2.5, card.range_tiles - 0.5)
        tiles = []
        for dx in (0.0, -2.0, 2.0):
            dy = np.sqrt(max(r * r - dx * dx, 1.0))
            t = _clip_tile(threat.x + dx, threat.y + dy)
            if _safe_for_ranged(*t, st) and t not in tiles:
                tiles.append(t)
        return tiles or [_clip_tile(threat.x, min(ARENA_H - 2, threat.y + r + 2))]
    return [_clip_tile(threat.x, threat.y + 1)]


def _push_lane(st: State) -> int:
    """0 = left, 1 = right. The weaker enemy tower, unless it is clearly
    better defended; ties go to where our own troops already are, then to
    the lane with fewer enemies -- never a fixed default."""
    et = st.enemy_towers
    if abs(et[0] - et[1]) > 0.1:
        return 0 if et[0] < et[1] else 1
    mid = ARENA_W / 2
    ours = [sum(1 for u in _allies(st) if (u.x < mid) == (lane == 0)) for lane in (0, 1)]
    if ours[0] != ours[1]:
        return 0 if ours[0] > ours[1] else 1
    theirs = [sum(1 for u in _enemies(st) if (u.x < mid) == (lane == 0)) for lane in (0, 1)]
    if theirs[0] != theirs[1]:
        return 0 if theirs[0] < theirs[1] else 1
    return int(st.t // 30) % 2          # alternate rather than always left


def _lane_defenders(st: State, lane: int) -> int:
    mid = ARENA_W / 2
    return sum(1 for u in _enemies(st)
               if (u.x < mid) == (lane == 0) and u.y < DEFEND_LINE)


def _push_tiles(card_id: int, st: State):
    """Offence, by role.

    tank      at the bridge for pressure, or behind the king tower so the
              push builds while it walks (the planner weighs both)
    support   behind our own tank if there is one; ranged support otherwise
              starts behind our princess tower, not alone at the bridge
    melee     at the bridge only into an undefended lane
    """
    card = BY_ID[card_id]
    role = ROLE.get(card.name, "melee-dps")
    lane = _push_lane(st)
    bx = BRIDGE_X[lane]
    if IS_BUILDING[card_id]:
        return [(bx, max(OWN_HALF_MIN_Y, MY_TOWER_Y - 3))]
    if role == "tank":
        return [(bx, OWN_HALF_MIN_Y), (bx, BEHIND_KING_Y)]   # bridge, or the back of the same lane
    tank = next((u for u in _allies(st) if ROLE.get(BY_ID[u.card_id].name) == "tank"), None)
    if tank is not None:                # follow the tank
        back = 3 if role in ("ranged", "air") else 1
        t = _clip_tile(tank.x, tank.y + back)
        if role != "ranged" or _safe_for_ranged(*t, st):
            return [t]
    if role == "ranged":
        return [(bx, MY_TOWER_Y + 2)]
    if _lane_defenders(st, lane) >= 2:
        return []                       # don't feed a lone troop into a defended lane
    return [(bx, OWN_HALF_MIN_Y)]


SWARM_MIN = 3           # this many small units bunched together: spell them


def _small_units_near(st: State, tile, radius=3.0):
    """Enemy units with a few hundred HP or less near a tile: the swarm a
    spell answers better than any troop (Goblins, Spear Goblins, Minions)."""
    return sum(1 for u in _enemies(st)
               if max_hp(u.card_id, u.level) <= 300
               and np.hypot(u.x - tile[0], u.y - tile[1]) <= radius)


def _our_tank_advancing(st: State) -> bool:
    """Our Giant is on the field and has not been stopped yet: back it up."""
    return any(ROLE.get(BY_ID[u.card_id].name) == "tank" and u.hp_frac > 0.3
               for u in _allies(st))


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
                n_small = _small_units_near(st, tile)
                bonus = 0.35 if n_small >= SWARM_MIN else 0.0
                out.append(Candidate(card_id, tile[0], tile[1],
                                     0.45 + 0.3 * min(value, 3.0) + bonus,
                                     f"spell value {value:.1f}"
                                     + (f", swarm of {n_small}" if bonus else "")))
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

        role = ROLE.get(BY_ID[card_id].name)
        tank_up = _our_tank_advancing(st)
        if pushing or (tank_up and role in ("ranged", "air", "melee-dps", "mini-tank")):
            for (x, y) in _push_tiles(card_id, st):
                score = 0.4 + 0.05 * COSTS[card_id]   # commit the big stuff
                why = "push"
                if role == "tank":
                    score += 0.25
                    if y >= BEHIND_KING_Y and st.own_elixir >= PUSH_AT and threat is None:
                        score += 0.2            # full elixir, quiet board: build it up
                        why = "push: Giant from the back"
                elif tank_up:
                    score += 0.3                # support our Giant
                    why = "support the Giant"
                if spare < RESERVE and not tank_up:
                    score -= 0.2
                out.append(Candidate(card_id, x, y, score, why))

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
