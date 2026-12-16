r"""The battle engine the planner thinks with.

Wraps ClashRoyaleEnv (C++, MIT; built by setup_engine.sh) behind the project's
own State, so nothing else needs to know its ids, axes or levels.

Why not sim.py any more (measured 2026-12-16): its troops walked 1.5x too
slowly, a Goblin Cage or Goblin Hut never did anything, troops had no splash,
and it knew 12 cards. This one knows 121, releases what buildings release,
copies a position in 4us and plays an empty match in ~1.4ms.

COORDINATES. Ours: 18x32 tiles, y=0 at the enemy king, us at the bottom. The
engine: 18x34, its team 0 at low y. Between the princess towers the engine has
21 tiles where the real arena has 19, and its speeds are measured in those
tiles; mapping linearly between the towers makes its troops walk at the speeds
on our own recordings (Knight 1.20 vs 1.19 tiles/s measured, Giant 0.90 vs
0.93, Mini P.E.K.K.A 1.80 vs 1.79).

LEVELS. Engine stats are level 11. Each side's cards are scaled by
1.1^(level-11), and towers likewise by king level.
"""

import functools

import clash_royale_env as cr
import numpy as np

from cards import BY_ID, CARDS, IS_SPELL, LEVEL_SCALE, TRAINING_CAMP_DECK
from state import ELIXIR_MAX, NOOP, OpponentModel, State, Unit, decode_action

TICKS = 10                      # engine ticks per second
MAX_TICKS = 3000                # 3:00 + 2:00 overtime
BY_ENGINE = {c.engine_id: c.id for c in CARDS}
# Towers do not follow the cards' +10% per level. Per king level from 1; levels
# 1, 4 and 5 agree with numbers read off our own phone (princess 1400 and 1750,
# king 2400 and 3096).
PRINCESS_HP = [1400, 1512, 1624, 1750, 1890, 2030, 2184, 2352, 2534, 2786, 3052, 3346, 3668, 4032, 4424, 4858]
KING_HP = [2400, 2568, 2736, 2904, 3096, 3312, 3528, 3768, 4008, 4392, 4824, 5304, 5832, 6408, 7032, 7728]
TOWER_DMG = [50, 54, 58, 62, 67, 72, 78, 84, 90, 99, 109, 119, 131, 144, 158, 174]


def to_engine_y(y, team=+1):
    """Our y -> engine y for something seen from OUR side of the board."""
    if y > 25.0:
        return 6.0 - (y - 25.0) * 0.7
    if y < 6.0:
        return 27.0 + (6.0 - y) * 0.7
    return 6.0 + (25.0 - y) * 21.0 / 19.0


def from_engine_y(ey):
    if ey < 6.0:
        return 25.0 + (6.0 - ey) / 0.7
    if ey > 27.0:
        return 6.0 - (ey - 27.0) / 0.7
    return 25.0 - (ey - 6.0) * 19.0 / 21.0


# Bodies released by other cards carry ids of their own; plan as if they were
# the closest card we have stats for.
CHILD_AS = {"Goblin Brawler": "Lumberjack", "Golemites": "Ice Golem", "Lava Pups": "Minions",
            "Goblin Drill Goblin": "Goblins"}


@functools.lru_cache(maxsize=None)
def _card_of_name(name):
    for c in CARDS:
        if c.name == name or c.name.rstrip("s") == name.rstrip("s"):
            return c.id
    alt = CHILD_AS.get(name)
    if alt is None:
        return None
    return _card_of_name(alt)


@functools.lru_cache(maxsize=4096)
def _max_hp(card_id, level):
    c = BY_ID[card_id]
    return max(1.0, c.hp * LEVEL_SCALE ** (level - c.start_level))


def _legal_deck(cards):
    """8 distinct engine ids. Pads with Training Camp cards; order puts no
    champion in a slot the engine refuses."""
    ids = list(dict.fromkeys(c for c in cards if c is not None))[:8]
    ids += [c for c in TRAINING_CAMP_DECK + list(range(8, len(CARDS))) if c not in ids][:8 - len(ids)]
    deck = [BY_ID[c].engine_id for c in ids]
    if cr.validate_deck_slots(deck):
        champs = [d for d in deck if cr.get_card_info(d)["is_champion"]]
        rest = [d for d in deck if d not in champs]
        deck = (rest[:1] + champs[:1] + rest[1:] + champs[1:])[:8]
        if cr.validate_deck_slots(deck):        # two champions seen: keep one
            extra = [BY_ID[c].engine_id for c in TRAINING_CAMP_DECK if BY_ID[c].engine_id not in deck]
            deck = (rest[:1] + champs[:1] + rest[1:] + extra)[:8]
    return deck


class Engine:
    """One position. `fork()` is cheap; act() then advance()."""

    def __init__(self, env, levels, king_level=(1, 1), decks=((), ())):
        self.env = env
        self.levels = levels            # {+1: [level per card id], -1: [...]}
        self.king_level = king_level
        self.decks = decks

    # ------------------------------------------------------------ building

    @classmethod
    def new(cls, deck=None, enemy_deck=None, levels=None, enemy_levels=None,
            king_level=1, enemy_king_level=None, seed=0):
        """A fresh match from 0:00."""
        start = [c.start_level for c in CARDS]
        lv = {+1: list(levels or start), -1: list(enemy_levels or start)}
        decks = _legal_deck(deck or TRAINING_CAMP_DECK), _legal_deck(enemy_deck or TRAINING_CAMP_DECK)
        env = cr.ClashRoyaleEnv(*decks, max_ticks=MAX_TICKS)
        env.seed(int(seed) & 0xFFFFFFFF)
        self = cls(env, lv, (king_level, enemy_king_level or king_level), decks)
        self._apply_levels()
        return self

    def _apply_levels(self):
        for t, team in ((0, +1), (1, -1)):
            for c in CARDS:
                self.env.set_card_strength(t, c.engine_id, LEVEL_SCALE ** (self.levels[team][c.id] - 11))
            lv = self.levels[team]
            self.env.set_card_strength(t, -1, LEVEL_SCALE ** (float(np.mean([lv[c] for c in TRAINING_CAMP_DECK])) - 11))
            k = min(len(KING_HP), max(1, self.king_level[t])) - 1
            self.env.set_tower_stats(t, 0, KING_HP[k], TOWER_DMG[k], 10)
            for slot in (1, 2):
                self.env.set_tower_stats(t, slot, PRINCESS_HP[k], TOWER_DMG[k], 8)

    @classmethod
    def from_state(cls, st: State, deck=None, enemy_deck=None, enemy_hand=None,
                   enemy_levels=None, enemy_king_level=None, pending=()):
        """The position the camera sees, with us as team +1. `enemy_deck` and
        `enemy_hand` are one guess of what we cannot see; the planner tries
        several. `pending`: our own cards tapped but not landed yet,
        [(card_id, x, y, seconds_left)]."""
        lv = [st.enemy.level_of(c.id, st.own_levels[c.id]) for c in CARDS] if enemy_levels is None else enemy_levels
        self = cls.new(deck or st.hand, enemy_deck or st.enemy.cards_seen, st.own_levels, lv,
                       st.king_level, enemy_king_level)
        env = self.env
        env.set_current_tick(int(min(st.t, MAX_TICKS / TICKS - 15) * TICKS))
        # ours / theirs are [left, right, king]; engine slots are king, left, right
        for t, fr in ((0, st.own_towers), (1, st.enemy_towers)):
            for slot, f in ((1, fr[0]), (2, fr[1]), (0, fr[2])):
                if f <= 0.0:
                    env.destroy_tower(t, slot)
                elif f < 1.0:
                    env.set_tower_hp(t, slot, max(1.0, f * env.get_tower_max_hp(t, slot)))
        self._set_hand(0, st.hand)
        if enemy_hand:
            self._set_hand(1, enemy_hand)
        env.set_elixir_for_team(0, float(st.own_elixir))
        env.set_elixir_for_team(1, float(st.enemy.elixir))
        for u in st.units:
            c = BY_ID[u.card_id]
            if IS_SPELL[u.card_id]:
                continue
            env.inject_body(c.engine_id, float(np.clip(u.x, 0, 17)), float(to_engine_y(u.y)),
                            0 if u.team == +1 else 1, float(max(0.02, u.hp_frac)), 0)
        for card_id, x, y, left in pending:
            if IS_SPELL[card_id]:
                continue
            env.inject(BY_ID[card_id].engine_id, float(x), float(to_engine_y(y)), 0,
                       deploy_ticks=max(0, int(left * TICKS)))
        return self

    def _set_hand(self, t, cards):
        want = [BY_ID[c].engine_id for c in dict.fromkeys(cards)]
        have = list(self.env.get_hand_for_team(t))
        hand = (want + [c for c in have if c not in want])[:len(have)]
        if not self.env.set_hand_for_team(t, hand):
            raise ValueError(f"engine refused hand {hand}")

    def fork(self):
        return Engine(self.env.snapshot(), self.levels, self.king_level, self.decks)

    # ------------------------------------------------------------ playing

    def _order(self, team, action):
        """-> (slot, x, engine y in that team's own frame) or a wait."""
        d = None if action is None or action == NOOP else decode_action(action)
        if d is None:
            return -1, 0.0, 0.0
        card_id, x, y = d
        hand = list(self.env.get_hand_for_team(0 if team == +1 else 1))
        eid = BY_ID[card_id].engine_id
        if eid not in hand:
            return -1, 0.0, 0.0
        ey = to_engine_y(y)
        if not IS_SPELL[card_id]:
            ey = min(ey, self.env.get_own_half_max_y() - 0.01)
        return hand.index(eid), float(x), float(ey)

    def advance(self, seconds, action=NOOP, enemy_action=NOOP):
        """Both actions are in the acting side's OWN frame, like State."""
        a, b = self._order(+1, action), self._order(-1, enemy_action)
        self.env.step_self_play_fast(a[0], a[1], a[2], b[0], 17.0 - b[1], b[2],
                                     max(1, int(round(seconds * TICKS))))

    @property
    def over(self):
        return self.env.is_game_over() or self.env.get_current_tick() >= MAX_TICKS

    @property
    def t(self):
        return self.env.get_current_tick() / TICKS

    # ------------------------------------------------------------ reading

    def towers(self, team):
        """[left, right, king] HP fractions, in OUR left/right for both teams."""
        t = 0 if team == +1 else 1
        f = lambda s: max(0.0, self.env.get_tower_hp(t, s) / max(1, self.env.get_tower_max_hp(t, s)))
        return [f(1), f(2), f(0)]

    def elixir(self, team):
        return self.env.get_elixir_for_team(0 if team == +1 else 1)

    def units(self):
        """[(card_id, team, x, y, hp_frac)] in our frame; towers and spells out."""
        out = []
        for u in self.env.get_units():
            if u.tower or not u.targetable:
                continue
            cid = BY_ENGINE.get(u.card_id)
            if cid is None:
                cid = _card_of_name(u.name)
            if cid is None or IS_SPELL[cid]:
                continue
            team = +1 if u.team == 0 else -1
            out.append((cid, team, u.x, from_engine_y(u.y),
                        min(1.0, u.hp / _max_hp(cid, self.levels[team][cid]))))
        return out

    def state_for(self, team) -> State:
        flip = team == -1
        units = []
        for cid, tm, x, y, hp in self.units():
            units.append(Unit(card_id=cid, team=tm * team, x=17.0 - x if flip else x,
                              y=31.0 - y if flip else y, hp_frac=hp, level=self.levels[tm][cid]))
        own, opp = self.towers(team), self.towers(-team)
        if flip:
            own, opp = [own[1], own[0], own[2]], [opp[1], opp[0], opp[2]]
        t = 0 if team == +1 else 1
        enemy = OpponentModel(elixir=self.elixir(-team))
        return State(t=self.t, own_elixir=self.elixir(team),
                     hand=[BY_ENGINE[c] for c in self.env.get_hand_for_team(t)], next_card=0,
                     units=units, own_towers=own, enemy_towers=opp, enemy=enemy,
                     own_levels=self.levels[team], king_level=self.king_level[t])

    def result(self):
        """+1 / 0 / -1 for us, then crowns for and against."""
        ours = sum(1 for f in self.towers(-1) if f <= 0)
        theirs = sum(1 for f in self.towers(+1) if f <= 0)
        if self.towers(-1)[2] <= 0: ours = 3
        if self.towers(+1)[2] <= 0: theirs = 3
        if ours != theirs:
            return (1 if ours > theirs else -1), ours, theirs
        lo = min(f for f in self.towers(+1) if f > 0), min(f for f in self.towers(-1) if f > 0)
        return (0 if abs(lo[0] - lo[1]) < 1e-6 else 1 if lo[0] > lo[1] else -1), ours, theirs
