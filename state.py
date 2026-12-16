r"""The shared game-state representation.

This is the keystone of the project: every other component talks through it.

    perception (CNN on real frames) ---\
                                        >--- State ---> to_tensor() ---> policy
    simulator (headless Python)     ---/              \-> action_mask()
                                                       \-> scripted bot rules

Because the simulator and the real game both produce a `State`, a policy
trained in-sim can be deployed on the real game with no changes. Because the
tensor shapes never change across curriculum stages, a checkpoint from stage 0
loads into stage 3.

Rules live here (legality, elixir, costs, cycle). Strategy does not -- that is
learned or scripted on top. See ROADMAP.md, "rules vs strategy".

numpy only, deliberately: no torch import in the state layer.
"""

from dataclasses import dataclass, field

import numpy as np

from cards import (BY_ID, COSTS, IS_SPELL, MAX_LEVEL, N_CARDS, START_LEVELS,
                   TRAINING_CAMP_DECK, max_hp)

# ---------------------------------------------------------------- geometry

ARENA_W = 18          # tiles across
ARENA_H = 32          # tiles down; y=0 is the enemy king, y=31 is ours
RIVER_ROWS = (15, 16)  # impassable band
OWN_HALF_MIN_Y = 17   # we may deploy troops at y >= this
N_TILES = ARENA_W * ARENA_H

# ---------------------------------------------------------------- elixir
# CALIBRATE in Phase 2.5 against recorded matches.
ELIXIR_MAX = 10.0
ELIXIR_PERIOD_1X = 2.8      # seconds per elixir, single speed
DOUBLE_ELIXIR_AT = 120.0    # seconds into the match
TRIPLE_ELIXIR_AT = 300.0    # overtime
MATCH_LENGTH = 180.0
DEPLOY_DELAY = 1.0          # seconds between tap and unit appearing

# ---------------------------------------------------------------- tensor spec

N_SPATIAL_CH = N_CARDS + 1  # one per card (signed HP fraction) + towers
SPATIAL_SHAPE = (N_SPATIAL_CH, ARENA_H, ARENA_W)

# vector layout, built once so the indices are never written by hand twice
def _vector_layout():
    layout, i = {}, 0
    def add(name, n):
        nonlocal i
        layout[name] = (i, i + n)
        i += n
    add("own_elixir", 1)        # 0..1 (normalised by ELIXIR_MAX)
    add("hand", N_CARDS)        # multi-hot: which cards are in hand now
    add("next_card", N_CARDS)   # one-hot: the card after the hand
    add("time_left", 1)         # 0..1
    add("elixir_rate", 1)       # 1x/2x/3x -> 1/3, 2/3, 1
    add("own_towers", 3)        # HP fractions: left princess, right, king
    add("enemy_towers", 3)
    add("enemy_elixir", 1)      # inferred, 0..1
    add("enemy_seen", N_CARDS)  # cards the enemy has revealed
    add("enemy_next", N_CARDS)  # predicted next 4 from the cycle, as multi-hot
    add("enemy_afford", N_CARDS)  # seen cards they can currently pay for
    add("own_levels", N_CARDS)    # our card levels / MAX_LEVEL
    add("enemy_levels", N_CARDS)  # theirs, read off the level badge
    add("level_edge", 1)          # mean(ours) - mean(theirs), centred at 0.5
    return layout, i

VEC, N_VEC = _vector_layout()

N_ACTIONS = N_CARDS * N_TILES + 1   # last index is no-op
NOOP = N_ACTIONS - 1


def encode_action(card_id: int, x: int, y: int) -> int:
    """An action is (card identity, tile) -- NOT (hand slot, tile). Hand slots
    shuffle as cards cycle; identities do not, so the policy generalises."""
    return card_id * N_TILES + y * ARENA_W + x


def decode_action(a: int):
    if a == NOOP:
        return None
    card_id, rest = divmod(a, N_TILES)
    y, x = divmod(rest, ARENA_W)
    return card_id, x, y


# ---------------------------------------------------------------- pieces

@dataclass
class Unit:
    card_id: int
    team: int        # +1 = ally, -1 = enemy
    x: float
    y: float
    hp_frac: float   # 0..1, read off the health bar by perception
    level: int = None  # from the level badge; None = this card's start level

    @property
    def hp(self) -> float:
        """Absolute HP = health-bar fraction x max HP at this unit's level.
        Perception can only see the fraction, so the level is what turns it
        into a number the simulator and the scripted bot can reason with."""
        return self.hp_frac * max_hp(self.card_id, self.level)

    @property
    def tile(self):
        return (int(np.clip(self.x, 0, ARENA_W - 1)),
                int(np.clip(self.y, 0, ARENA_H - 1)))


@dataclass
class OpponentModel:
    """Everything we can *compute* about the opponent rather than learn.

    Elixir is deterministic: it regenerates on a fixed clock and drops by the
    printed cost of each card we watch them play. The deck cycle is
    deterministic too: Clash Royale cycles 8 cards in a fixed order, so once
    we have seen all 8 we know their next four exactly.
    """
    elixir: float = 5.0
    cards_seen: list = field(default_factory=list)   # in first-play order
    play_log: list = field(default_factory=list)     # (t, card_id)
    # Card levels, learned from the level badge as each card is first seen.
    # Unseen cards are assumed to match our own level, which is what ladder
    # matchmaking roughly delivers.
    levels: dict = field(default_factory=dict)       # card_id -> level
    support: dict = field(default_factory=dict)      # card_id -> sightings backing it

    def likely_deck(self) -> list:
        """At most 8 cards: the best supported ones, in first-play order. A
        deck has 8, so anything beyond that was a misreading."""
        top = sorted(self.cards_seen, key=lambda c: -self.support.get(c, 0))[:8]
        return [c for c in self.cards_seen if c in top]

    def tick(self, dt: float, rate: float):
        self.elixir = min(ELIXIR_MAX, self.elixir + dt * rate / ELIXIR_PERIOD_1X)

    def observe_play(self, t: float, card_id: int, level: int = None):
        self.elixir = max(0.0, self.elixir - COSTS[card_id])
        self.play_log.append((t, card_id))
        if card_id not in self.cards_seen:
            self.cards_seen.append(card_id)
        if level is not None:
            self.levels[card_id] = level

    def level_of(self, card_id: int, default: int = None) -> int:
        if card_id in self.levels:
            return self.levels[card_id]
        return BY_ID[card_id].start_level if default is None else default

    def predicted_next(self, k: int = 4) -> list:
        """The next k cards they will draw, if we know the full cycle."""
        if len(self.cards_seen) < 8:
            return []
        order = [c for _, c in self.play_log]
        cycle, pos = self.cards_seen, len(order) % 8
        return [cycle[(pos + i) % 8] for i in range(k)]

    def affordable(self) -> list:
        return [c for c in self.cards_seen if COSTS[c] <= self.elixir]


def elixir_rate(t: float) -> float:
    """Multiplier on the base elixir clock at match time t."""
    if t >= TRIPLE_ELIXIR_AT:
        return 3.0
    if t >= DOUBLE_ELIXIR_AT:
        return 2.0
    return 1.0


# ---------------------------------------------------------------- the state

@dataclass
class State:
    t: float = 0.0                       # seconds since match start
    own_elixir: float = 5.0
    hand: list = field(default_factory=lambda: [0, 1, 2, 3])  # 4 card ids
    next_card: int = 4
    units: list = field(default_factory=list)
    own_towers: list = field(default_factory=lambda: [1.0, 1.0, 1.0])   # L, R, King
    enemy_towers: list = field(default_factory=lambda: [1.0, 1.0, 1.0])
    enemy: OpponentModel = field(default_factory=OpponentModel)
    # Our card levels, indexed by card id. A fresh account holds each card at
    # its rarity's starting level -- commons 1, rares 3 -- not all at 1. This
    # rises as the account upgrades, and the policy sees it, so a checkpoint
    # stays valid as the cards level up.
    own_levels: list = field(default_factory=lambda: list(START_LEVELS))
    king_level: int = 1

    # ------------------------------------------------------------ encoding

    def to_tensor(self):
        """-> (spatial [C,H,W] float32, vector [V] float32)

        Spatial: channel c holds, per tile, the signed HP fraction of units of
        card c -- positive for ours, negative for theirs. Signing the value is
        what lets one channel per card carry both teams, and it means the
        network sees "a nearly-dead enemy Giant" as a small negative number
        rather than needing a separate health plane.
        """
        sp = np.zeros(SPATIAL_SHAPE, dtype=np.float32)
        for u in self.units:
            x, y = u.tile
            sp[u.card_id, y, x] += u.team * u.hp_frac

        # towers occupy the last channel, at their fixed positions
        for (x, y), hp in zip(self._tower_tiles(+1), self.own_towers):
            sp[N_CARDS, y, x] += hp
        for (x, y), hp in zip(self._tower_tiles(-1), self.enemy_towers):
            sp[N_CARDS, y, x] -= hp

        v = np.zeros(N_VEC, dtype=np.float32)
        def put(name, vals):
            a, b = VEC[name]
            v[a:b] = vals

        put("own_elixir", self.own_elixir / ELIXIR_MAX)
        h = np.zeros(N_CARDS, dtype=np.float32)
        for c in self.hand:
            h[c] = 1.0
        put("hand", h)
        nx = np.zeros(N_CARDS, dtype=np.float32)
        nx[self.next_card] = 1.0
        put("next_card", nx)
        put("time_left", max(0.0, (MATCH_LENGTH - self.t) / MATCH_LENGTH))
        put("elixir_rate", elixir_rate(self.t) / 3.0)
        put("own_towers", self.own_towers)
        put("enemy_towers", self.enemy_towers)
        put("enemy_elixir", self.enemy.elixir / ELIXIR_MAX)
        put("enemy_seen", _multi_hot(self.enemy.cards_seen))
        put("enemy_next", _multi_hot(self.enemy.predicted_next(4)))
        put("enemy_afford", _multi_hot(self.enemy.affordable()))

        # Raw level numbers are not comparable across rarities (a rare starts
        # at 3), so the network is fed UPGRADE STEPS above each card's own
        # starting level. That is the quantity that actually means "stronger".
        start = np.asarray(START_LEVELS, dtype=np.float32)
        ours = np.asarray(self.own_levels, dtype=np.float32)
        theirs = np.asarray([self.enemy.level_of(c, int(ours[c]))
                             for c in range(N_CARDS)], dtype=np.float32)
        span = MAX_LEVEL - start
        put("own_levels", (ours - start) / span)
        put("enemy_levels", (theirs - start) / span)
        # Centred at 0.5 so "even levels" is a neutral input rather than zero.
        put("level_edge", 0.5 + (ours - theirs).mean() / (2 * MAX_LEVEL))
        return sp, v

    @staticmethod
    def _tower_tiles(team: int):
        """(x, y) of left princess, right princess, king for a team."""
        if team == +1:                       # ours, bottom of the screen
            return [(3, 25), (14, 25), (9, 30)]
        return [(3, 6), (14, 6), (9, 1)]     # theirs, top

    # ------------------------------------------------------------ legality

    def action_mask(self):
        """-> bool[N_ACTIONS]. True where the action is *legal*, which is a
        rule, not a judgement. The policy never has to learn that it cannot
        afford a card or that troops may not be dropped in the enemy half: the
        mask makes those actions unselectable, so every gradient step is spent
        on strategy instead of on re-deriving the rulebook.
        """
        mask = np.zeros(N_ACTIONS, dtype=bool)
        mask[NOOP] = True                    # doing nothing is always legal
        for card_id in self.hand:
            if COSTS[card_id] > self.own_elixir:
                continue
            mask[card_id * N_TILES:(card_id + 1) * N_TILES] = \
                self._placeable(card_id).reshape(-1)
        return mask

    def _placeable(self, card_id: int):
        """-> bool[H, W] of tiles this card may be dropped on."""
        ok = np.zeros((ARENA_H, ARENA_W), dtype=bool)
        if IS_SPELL[card_id]:
            ok[:, :] = True                  # spells go anywhere
            return ok
        ok[OWN_HALF_MIN_Y:, :] = True        # troops/buildings: own half only
        ok[RIVER_ROWS[0]:RIVER_ROWS[1] + 1, :] = False
        return ok

    # ------------------------------------------------------------ dynamics

    def legal_actions(self):
        return np.flatnonzero(self.action_mask())

    def advance_clock(self, dt: float):
        """Only the bookkeeping both the sim and the real game agree on:
        time, our elixir, their inferred elixir. Unit movement and combat
        belong to the simulator (Phase 3), not here."""
        rate = elixir_rate(self.t)
        self.t += dt
        self.own_elixir = min(ELIXIR_MAX,
                              self.own_elixir + dt * rate / ELIXIR_PERIOD_1X)
        self.enemy.tick(dt, rate)


def _multi_hot(ids):
    v = np.zeros(N_CARDS, dtype=np.float32)
    for c in ids:
        v[c] = 1.0
    return v


def initial_state(deck=None, upgrades: int = 0, king_level: int = 1) -> State:
    """Default is a fresh account: the Training Camp 8 at their starting
    levels (commons 1, rares 3). `upgrades` adds n levels to every card, which
    is the honest way to say "a slightly upgraded account" without pretending
    a rare and a common sit at the same number."""
    deck = deck or list(TRAINING_CAMP_DECK)
    levels = [min(MAX_LEVEL, s + upgrades) for s in START_LEVELS]
    return State(hand=deck[:4], next_card=deck[4],
                 own_levels=levels, king_level=king_level)


if __name__ == "__main__":
    s = initial_state()
    sp, v = s.to_tensor()
    print(f"spatial {sp.shape} ({sp.size} floats)   vector {v.shape}")
    print(f"actions {N_ACTIONS}   legal right now {len(s.legal_actions())}")
