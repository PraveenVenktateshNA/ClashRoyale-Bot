r"""Headless Clash Royale simulator for the Arena 1 card set.

Deliberately a *simplification*, not a clone. It models the mechanics that
decide Arena 1 matches:

    elixir, deck cycling, deploy delay, lane pathing, target selection
    (including air/ground and Giant's building-only aggro), hit-speed combat,
    splash spells, tower damage, crowns and the match clock.

It does not model: charge mechanics, death damage, spawner-building troops
beyond a simple timer, knockback, deploy-time invulnerability, overtime,
or anything about the UI.

Fidelity is NOT assumed. The constants it runs on come from cards.py, where
they are marked CALIBRATE, and Phase 2.5 fits them to recorded matches
(ROADMAP.md, "sim mismatch" under Risks). Until then this is a sparring
partner for the scripted bot, not ground truth.

Run `python sim.py` to play a random-vs-random match.
"""

import copy
from dataclasses import dataclass, field

import numpy as np

from cards import (BY_ID, COSTS, IS_BUILDING, IS_SPELL, PRINCESS_DAMAGE_L1,
                   PRINCESS_HIT_SPEED, PRINCESS_RANGE, TRAINING_CAMP_DECK,
                   Kind, damage, max_hp, scale, tower_hp)
from state import (ARENA_H, ARENA_W, DEPLOY_DELAY, ELIXIR_MAX, MATCH_LENGTH,
                   NOOP, OpponentModel, State, Unit, decode_action,
                   elixir_rate, ELIXIR_PERIOD_1X)

TICK = 0.1                 # seconds per simulation step
SPELL_RADIUS = 2.5         # tiles; Fireball (wiki: area 2.5)
SPELL_RADII = {"Arrows": 3.5, "Fireball": 2.5}   # wiki, Dec 2026
BRIDGE_X = (3.0, 14.0)     # the two crossings
RIVER_Y = 15.5
AGGRO_RANGE = 5.5          # how far a unit will deviate to attack something


def _dist(a, b) -> float:
    return float(np.hypot(a.x - b.x, a.y - b.y))


@dataclass
class Entity:
    """A unit or a tower on the field. Towers are entities so that targeting
    and combat have exactly one code path."""
    card_id: int            # -1 for towers
    team: int               # +1 bottom (ours), -1 top (theirs)
    x: float
    y: float
    hp: float
    max_hp: float
    level: int
    is_tower: bool = False
    is_king: bool = False
    tower_idx: int = -1     # 0 left, 1 right, 2 king
    next_hit_t: float = 0.0
    spawn_t: float = 0.0
    lifetime: float = 0.0   # buildings: despawn after this
    target: object = None

    @property
    def alive(self) -> bool:
        return self.hp > 0

    @property
    def hp_frac(self) -> float:
        return max(0.0, self.hp / self.max_hp)

    @property
    def card(self):
        return None if self.is_tower else BY_ID[self.card_id]

    @property
    def is_air(self) -> bool:
        return not self.is_tower and self.card.is_air

    @property
    def hits_air(self) -> bool:
        return True if self.is_tower else self.card.hits_air

    @property
    def is_building(self) -> bool:
        return self.is_tower or IS_BUILDING[self.card_id]

    @property
    def speed(self) -> float:
        return 0.0 if self.is_tower else self.card.speed

    @property
    def reach(self) -> float:
        return PRINCESS_RANGE if self.is_tower else self.card.range_tiles

    @property
    def hit_speed(self) -> float:
        return PRINCESS_HIT_SPEED if self.is_tower else self.card.hit_speed

    @property
    def damage(self) -> float:
        if self.is_tower:
            return scale(PRINCESS_DAMAGE_L1, self.level, 1)
        return damage(self.card_id, self.level)

    @property
    def targets_buildings_only(self) -> bool:
        """Giant walks past troops and only hits buildings. This single flag
        is most of what makes a beatdown deck feel different to play."""
        return not self.is_tower and self.card.name == "Giant"


@dataclass
class Deck:
    """The 8-card cycle: 4 in hand, the rest queued in a fixed order."""
    cards: list
    hand: list = field(default_factory=list)
    queue: list = field(default_factory=list)

    def __post_init__(self):
        if not self.hand:
            order = list(self.cards)
            self.hand, self.queue = order[:4], order[4:]

    @property
    def next_card(self) -> int:
        return self.queue[0]

    def play(self, card_id: int):
        """Playing a card sends it to the back and draws the queue head into
        that slot -- which is why actions are keyed on card identity, not on
        hand position."""
        if card_id not in self.hand:
            raise ValueError(f"{BY_ID[card_id].name} is not in hand")
        self.hand[self.hand.index(card_id)] = self.queue.pop(0)
        self.queue.append(card_id)


@dataclass
class Side:
    deck: Deck
    levels: list
    elixir: float = 5.0
    king_level: int = 1
    crowns: int = 0


class Sim:
    """One match. `step(action_p1, action_p2)` advances by TICK seconds."""

    def __init__(self, deck1=None, deck2=None, levels1=None, levels2=None,
                 seed=None, shuffle=True):
        from cards import START_LEVELS
        self.rng = np.random.default_rng(seed)
        # Time is counted in integer ticks, never accumulated as a float.
        # Summing 0.1 ten times gives 0.9999999999999999, which silently made
        # every `t >= deadline` comparison miss by one tick.
        self.ticks = 0
        self.entities: list = []
        self.pending: list = []        # (ready_tick, team, card_id, x, y)
        # Real Clash Royale shuffles the 8-card cycle at match start. Without
        # this, `seed` reaches nothing but `random_policy`, so two
        # deterministic policies replay one identical match for every seed --
        # and 200 "matches" are 1 match reported 200 times, with a confidence
        # interval that means nothing. Shuffling is what makes a seed a match.
        self.sides = {
            +1: Side(Deck(self._order(deck1, shuffle)),
                     list(levels1 or START_LEVELS)),
            -1: Side(Deck(self._order(deck2, shuffle)),
                     list(levels2 or START_LEVELS)),
        }
        self.opp_model = {+1: OpponentModel(), -1: OpponentModel()}
        for team in (+1, -1):
            self._spawn_towers(team)

    def _order(self, deck, shuffle: bool) -> list:
        """The starting cycle order for one side. Both sides draw from the
        same rng in a fixed order, so one seed reproduces one whole match."""
        order = list(deck or TRAINING_CAMP_DECK)
        if shuffle:
            self.rng.shuffle(order)
        return order

    @property
    def t(self) -> float:
        """Match time in seconds, derived from the tick count so it is exact."""
        return self.ticks * TICK

    # ------------------------------------------------------------ setup

    def _spawn_towers(self, team: int):
        tiles = State._tower_tiles(team)
        for idx, (x, y) in enumerate(tiles):
            king = idx == 2
            hp = tower_hp(self.sides[team].king_level, king=king)
            self.entities.append(Entity(
                card_id=-1, team=team, x=float(x), y=float(y), hp=hp,
                max_hp=hp, level=self.sides[team].king_level, is_tower=True,
                is_king=king, tower_idx=idx))

    @classmethod
    def from_state(cls, st: State, deck=None, enemy_levels=None):
        """Rebuild a Sim from a perceived State, with us as team +1, so the
        planner can think forward from what the camera sees.

        A frame does not show everything the simulator needs. Each gap is
        filled with the least surprising guess, named here so it can be
        replaced when perception learns to see it:

          * our queue order -- the cards not in hand, in deck order, with
            `st.next_card` first when it is known;
          * the enemy deck -- the cards seen so far, padded from the Arena 1
            pool; their hand is the predicted cycle when all 8 are known;
          * enemy levels -- starting levels unless the model has seen badges;
          * cards tapped under a second ago are invisible until they land.

        Unit lifetimes restart now, because a frame does not show a unit's
        age; that only matters for buildings, which expire."""
        from cards import CARDS
        sim = cls(deck1=deck, levels1=st.own_levels, levels2=enemy_levels,
                  shuffle=False)
        sim.ticks = int(round(st.t / TICK))

        # Towers were spawned at king level 1; respawn at the real level.
        sim.entities = []
        for team in (+1, -1):
            sim.sides[team].king_level = st.king_level
            sim._spawn_towers(team)
        for team, fracs in ((+1, st.own_towers), (-1, st.enemy_towers)):
            for t in sim.towers(team):
                t.hp = t.max_hp * float(fracs[t.tower_idx])
        for team in (+1, -1):
            sim.sides[team].crowns = sum(1 for t in sim.towers(-team)
                                         if not t.alive)

        us = sim.sides[+1]
        cards = list(deck or TRAINING_CAMP_DECK)
        hand = [c for c in st.hand if c in cards]
        queue = [c for c in cards if c not in hand]
        if st.next_card in queue:
            queue.remove(st.next_card)
            queue.insert(0, st.next_card)
        us.deck = Deck(cards, hand=hand, queue=queue)
        us.elixir = st.own_elixir

        them = sim.sides[-1]
        seen = list(st.enemy.cards_seen)
        pool = TRAINING_CAMP_DECK + [c.id for c in CARDS]
        edeck = (seen + [c for c in dict.fromkeys(pool) if c not in seen])[:8]
        ehand = st.enemy.predicted_next(4) or edeck[:4]
        them.deck = Deck(edeck, hand=list(ehand),
                         queue=[c for c in edeck if c not in ehand])
        them.elixir = st.enemy.elixir
        sim.opp_model[+1] = copy.deepcopy(st.enemy)

        for u in st.units:
            if IS_SPELL[u.card_id]:
                continue
            level = u.level or sim.sides[u.team].levels[u.card_id]
            hp = max_hp(u.card_id, level)
            sim.entities.append(Entity(
                card_id=u.card_id, team=u.team, x=float(u.x), y=float(u.y),
                hp=hp * u.hp_frac, max_hp=hp, level=level, spawn_t=sim.t,
                lifetime=BY_ID[u.card_id].lifetime, next_hit_t=sim.t))
        return sim

    def towers(self, team: int):
        return [e for e in self.entities if e.is_tower and e.team == team]

    # ------------------------------------------------------------ actions

    def legal(self, team: int):
        return self.state_for(team).action_mask()

    def apply(self, team: int, action: int) -> bool:
        """Queue a deployment. Returns False if the action was illegal, which
        the caller should treat as a bug in its masking, not as a no-op."""
        if action is None or action == NOOP:
            return True
        decoded = decode_action(action)
        if decoded is None:
            return True
        card_id, x, y = decoded
        side = self.sides[team]
        if card_id not in side.deck.hand or COSTS[card_id] > side.elixir:
            return False
        if not self.state_for(team).action_mask()[action]:
            return False

        side.elixir -= COSTS[card_id]
        side.deck.play(card_id)
        # The enemy's model of us updates the moment the card lands.
        self.opp_model[-team].observe_play(self.t, card_id,
                                          level=side.levels[card_id])
        # Tiles are given in the acting side's own frame; flip for the top.
        wy = y if team == +1 else (ARENA_H - 1 - y)
        ready = self.ticks + int(round(DEPLOY_DELAY / TICK))
        self.pending.append((ready, team, card_id, float(x), float(wy)))
        return True

    # ------------------------------------------------------------ tick

    def step(self, action_p1=None, action_p2=None):
        ok1 = self.apply(+1, action_p1)
        ok2 = self.apply(-1, action_p2)

        self._regen_elixir()
        self._resolve_pending()
        self._acquire_targets()
        self._move()
        self._fight()
        self._expire()
        self.ticks += 1
        return ok1 and ok2

    def _regen_elixir(self):
        rate = elixir_rate(self.t)
        for team in (+1, -1):
            s = self.sides[team]
            s.elixir = min(ELIXIR_MAX,
                           s.elixir + TICK * rate / ELIXIR_PERIOD_1X)
            self.opp_model[team].tick(TICK, rate)

    def _resolve_pending(self):
        """Deploy delay: a card tapped now lands ~1s later, which is why
        reacting to a push is slower than it looks on screen."""
        still = []
        for ready_tick, team, card_id, x, y in self.pending:
            if self.ticks < ready_tick:
                still.append((ready_tick, team, card_id, x, y))
                continue
            card, level = BY_ID[card_id], self.sides[team].levels[card_id]
            if IS_SPELL[card_id]:
                self._cast_spell(card_id, team, x, y, level)
            else:
                for i in range(card.count):
                    jx = x + (i - (card.count - 1) / 2) * 0.6
                    hp = max_hp(card_id, level)
                    self.entities.append(Entity(
                        card_id=card_id, team=team, x=float(np.clip(jx, 0, ARENA_W - 1)),
                        y=y, hp=hp, max_hp=hp, level=level, spawn_t=self.t,
                        lifetime=card.lifetime,
                        next_hit_t=self.t + card.hit_speed))
        self.pending = still

    def _cast_spell(self, card_id: int, team: int, x: float, y: float, level: int):
        dmg = damage(card_id, level)
        for e in self.entities:
            if e.team == team or not e.alive:
                continue
            if np.hypot(e.x - x, e.y - y) <= SPELL_RADII.get(BY_ID[card_id].name, SPELL_RADIUS):
                # Spells do reduced damage to crown towers in the real game.
                e.hp -= dmg * (0.35 if e.is_tower else 1.0)

    def _acquire_targets(self):
        for e in self.entities:
            if not e.alive:
                continue
            if e.target is not None and not e.target.alive:
                e.target = None
            if e.target is not None and _dist(e, e.target) <= e.reach + 0.5:
                continue
            e.target = self._pick_target(e)

    def _pick_target(self, e: Entity):
        best, best_d = None, float("inf")
        for o in self.entities:
            if o.team == e.team or not o.alive:
                continue
            if o.is_air and not e.hits_air:
                continue
            if e.targets_buildings_only and not o.is_building:
                continue
            # The king tower only becomes targetable once a princess falls or
            # it is itself hit; approximate it as lowest priority.
            d = _dist(e, o)
            if o.is_king:
                d += 100.0
            if o.is_tower:
                d += 0.0 if e.is_building or e.targets_buildings_only else 0.0
            elif not e.is_tower and d > AGGRO_RANGE + e.reach:
                continue        # too far to care; keep walking
            if d < best_d:
                best, best_d = o, d
        return best

    def _move(self):
        for e in self.entities:
            if not e.alive or e.speed == 0.0 or e.is_building:
                continue
            tx, ty = self._waypoint(e)
            dx, dy = tx - e.x, ty - e.y
            dist = float(np.hypot(dx, dy))
            stop = e.reach if (e.target is not None and
                               (tx, ty) == (e.target.x, e.target.y)) else 0.1
            if dist <= stop:
                continue
            stepsize = min(e.speed * TICK, dist - stop)
            e.x += dx / dist * stepsize
            e.y += dy / dist * stepsize

    def _waypoint(self, e: Entity):
        """Pathing, simplified: head for your own side's bridge until across
        the river, then go to the target. Real CR pathing is a flow field;
        this reproduces the thing that matters, which is that troops funnel
        through two chokepoints."""
        if e.target is not None and _dist(e, e.target) <= AGGRO_RANGE + e.reach:
            return e.target.x, e.target.y
        crossed = (e.y < RIVER_Y) if e.team == +1 else (e.y > RIVER_Y)
        if not crossed:
            bx = BRIDGE_X[0] if e.x < ARENA_W / 2 else BRIDGE_X[1]
            return bx, RIVER_Y - 0.5 * e.team
        if e.target is not None:
            return e.target.x, e.target.y
        enemy_towers = [t for t in self.towers(-e.team) if t.alive and not t.is_king]
        if enemy_towers:
            t = min(enemy_towers, key=lambda t: abs(t.x - e.x))
            return t.x, t.y
        king = [t for t in self.towers(-e.team) if t.alive]
        return (king[0].x, king[0].y) if king else (e.x, e.y)

    def _fight(self):
        for e in self.entities:
            if not e.alive or e.target is None or e.hit_speed <= 0:
                continue
            if e.is_building and not e.is_tower:
                continue       # spawner output is not modelled yet
            if _dist(e, e.target) > e.reach + 0.5:
                continue
            if self.t >= e.next_hit_t:
                e.target.hp -= e.damage
                e.next_hit_t = self.t + e.hit_speed

    def _expire(self):
        for e in self.entities:
            if (e.lifetime and not e.is_tower
                    and self.t - e.spawn_t >= e.lifetime):
                e.hp = 0.0
        for e in self.entities:
            if e.is_tower and not e.alive:
                self.sides[-e.team].crowns = max(
                    self.sides[-e.team].crowns,
                    sum(1 for t in self.towers(e.team) if not t.alive))
        self.entities = [e for e in self.entities if e.alive or e.is_tower]

    # ------------------------------------------------------------ readout

    def state_for(self, team: int) -> State:
        """The same `State` the perception layer produces from a screenshot.
        A policy cannot tell whether it is looking at the sim or the phone --
        that is the whole point of the state layer."""
        side = self.sides[team]
        units = []
        for e in self.entities:
            if e.is_tower or not e.alive:
                continue
            y = e.y if team == +1 else (ARENA_H - 1 - e.y)
            units.append(Unit(card_id=e.card_id, team=(1 if e.team == team else -1),
                              x=e.x, y=y, hp_frac=e.hp_frac, level=e.level))
        own = [t.hp_frac for t in sorted(self.towers(team), key=lambda t: t.tower_idx)]
        opp = [t.hp_frac for t in sorted(self.towers(-team), key=lambda t: t.tower_idx)]
        return State(t=self.t, own_elixir=side.elixir, hand=list(side.deck.hand),
                     next_card=side.deck.next_card, units=units,
                     own_towers=own, enemy_towers=opp,
                     enemy=self.opp_model[team], own_levels=list(side.levels),
                     king_level=side.king_level)

    @property
    def over(self) -> bool:
        if self.t >= MATCH_LENGTH:
            return True
        return any(not t.alive for team in (+1, -1)
                   for t in self.towers(team) if t.is_king)

    def result(self):
        """-> (+1, -1 or 0) for a win from player 1's perspective."""
        c1 = sum(1 for t in self.towers(-1) if not t.alive)
        c2 = sum(1 for t in self.towers(+1) if not t.alive)
        if c1 != c2:
            return (1 if c1 > c2 else -1), c1, c2
        # Tiebreak on remaining tower HP, as sudden death is not modelled.
        h1 = sum(t.hp_frac for t in self.towers(+1))
        h2 = sum(t.hp_frac for t in self.towers(-1))
        if abs(h1 - h2) < 1e-6:
            return 0, c1, c2
        return (1 if h1 > h2 else -1), c1, c2


def random_policy(sim: Sim, team: int, rng, p_play: float = 0.04):
    """Plays a legal card at a random legal tile, rarely. Useful as a floor:
    anything that cannot beat this is broken."""
    if rng.random() > p_play:
        return NOOP
    legal = np.flatnonzero(sim.state_for(team).action_mask())
    legal = legal[legal != NOOP]
    return int(rng.choice(legal)) if len(legal) else NOOP


def play_match(policy1, policy2, seed=None, **kw) -> tuple:
    sim = Sim(seed=seed, **kw)
    while not sim.over:
        sim.step(policy1(sim, +1), policy2(sim, -1))
    return sim.result() + (sim.t,)


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    pol = lambda s, t: random_policy(s, t, rng)

    t0 = time.perf_counter()
    n = 20
    wins = {1: 0, -1: 0, 0: 0}
    for i in range(n):
        res, c1, c2, dur = play_match(pol, pol, seed=i)
        wins[res] += 1
    dt = time.perf_counter() - t0
    print(f"{n} random-vs-random matches in {dt:.1f}s "
          f"({n / dt * 60:.0f} matches/min, {MATCH_LENGTH / (dt / n):.0f}x realtime)")
    print(f"p1 {wins[1]}  p2 {wins[-1]}  draw {wins[0]}")

    sim = Sim(seed=7)
    while not sim.over:
        sim.step(pol(sim, +1), pol(sim, -1))
        if abs(sim.t % 30.0) < TICK / 2:
            st = sim.state_for(+1)
            print(f"t={sim.t:5.1f}  elixir {st.own_elixir:4.1f}  "
                  f"units {len(st.units):2d}  "
                  f"towers {[round(h, 2) for h in st.own_towers]} vs "
                  f"{[round(h, 2) for h in st.enemy_towers]}")
    print("result", sim.result())
