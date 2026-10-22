"""Arena 1 card table: the 12 cards a fresh account actually has.

Training Camp (the 8 you start with, and a legal deck on its own):
    Knight, Archers, Arrows, Giant, Musketeer, Mini P.E.K.K.A, Fireball, Minions
Arena 1 / Goblin Stadium unlocks:
    Spear Goblins, Goblins, Goblin Hut, Goblin Cage

Nothing else goes in here until the whole pipeline works end to end -- see
ROADMAP.md, "scope creep" under Risks.

LEVELS. A fresh account plays level-1 cards, not level 11, so the stats below
are LEVEL 1 base values and every lookup goes through `stat_at_level()`. Clash
Royale scales HP and damage by +10% compounding per level, so level n is
base * 1.1^(n-1) -- level 11 is 2.59x level 1, which is why using level-11
numbers would have made the simulator wrong by a factor of two and a half.

All numbers are approximate and marked CALIBRATE: they get fitted from
recorded match data in Phase 2.5. They exist so the simulator and the
perception layer have something to multiply the health-bar fraction by.
"""

from dataclasses import dataclass
from enum import Enum

LEVEL_SCALE = 1.1       # +10% per level, compounding
MAX_LEVEL = 14
START_LEVEL = 1         # a fresh account


class Kind(Enum):
    TROOP = "troop"
    SPELL = "spell"
    BUILDING = "building"


class Rarity(Enum):
    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"


@dataclass(frozen=True)
class Card:
    id: int
    name: str
    cost: int
    kind: Kind
    rarity: Rarity
    count: int          # units spawned per deploy (Archers=2, Goblins=3, ...)
    hp: int             # per unit AT LEVEL 1; 0 for spells      CALIBRATE
    damage: int         # per hit per unit AT LEVEL 1            CALIBRATE
    hits_air: bool      # can it target air units
    is_air: bool        # is it itself an air unit
    speed: float        # tiles/sec: 0.6 slow .. 1.2 very fast   CALIBRATE
    range_tiles: float  # 0.8 = melee                            CALIBRATE
    hit_speed: float    # seconds between hits                   CALIBRATE
    lifetime: float = 0.0   # buildings only, seconds            CALIBRATE
    arena: int = 0          # 0 = training camp, 1 = Goblin Stadium


# fmt: off
CARDS = [
    # --- Training Camp (arena 0) -------------------------------------------
    #     id  name            cost  kind          rarity         cnt   hp  dmg   air  isair spd  rng  hitspd
    Card(  0, "Knight",          3, Kind.TROOP,    Rarity.COMMON,  1,  690,  75, False, False, 0.8, 0.8, 1.2),
    Card(  1, "Archers",         3, Kind.TROOP,    Rarity.COMMON,  2,  125,  42,  True, False, 0.8, 5.0, 1.2),
    Card(  2, "Arrows",          3, Kind.SPELL,    Rarity.COMMON,  0,    0, 144,  True, False, 0.0, 0.0, 0.0),
    Card(  3, "Giant",           5, Kind.TROOP,    Rarity.RARE,    1, 2000, 126, False, False, 0.6, 0.8, 1.5),
    Card(  4, "Musketeer",       4, Kind.TROOP,    Rarity.RARE,    1,  340, 103,  True, False, 0.8, 6.0, 1.0),
    Card(  5, "Mini P.E.K.K.A",  4, Kind.TROOP,    Rarity.RARE,    1,  600, 325, False, False, 1.0, 0.8, 1.8),
    Card(  6, "Fireball",        4, Kind.SPELL,    Rarity.RARE,    0,    0, 325,  True, False, 0.0, 0.0, 0.0),
    Card(  7, "Minions",         3, Kind.TROOP,    Rarity.COMMON,  3,   90,  40,  True,  True, 1.2, 1.6, 1.0),
    # --- Arena 1, Goblin Stadium ------------------------------------------
    Card(  8, "Spear Goblins",   2, Kind.TROOP,    Rarity.COMMON,  3,   52,  24,  True, False, 1.2, 5.0, 1.3, 0.0, 1),
    Card(  9, "Goblins",         2, Kind.TROOP,    Rarity.COMMON,  3,   79,  47, False, False, 1.2, 0.8, 1.1, 0.0, 1),
    Card( 10, "Goblin Hut",      5, Kind.BUILDING, Rarity.RARE,    1,  500,   0, False, False, 0.0, 0.0, 4.9, 40.0, 1),
    Card( 11, "Goblin Cage",     4, Kind.BUILDING, Rarity.RARE,    1,  560,   0, False, False, 0.0, 0.0, 0.0, 30.0, 1),
]
# fmt: on

N_CARDS = len(CARDS)
BY_NAME = {c.name: c for c in CARDS}
BY_ID = {c.id: c for c in CARDS}

assert [c.id for c in CARDS] == list(range(N_CARDS)), "card ids must be dense 0..N-1"

COSTS = [c.cost for c in CARDS]
IS_SPELL = [c.kind is Kind.SPELL for c in CARDS]
IS_BUILDING = [c.kind is Kind.BUILDING for c in CARDS]

# The 8 Training Camp cards are a complete legal deck, which makes them the
# obvious starting deck: they need no unlocks at all.
TRAINING_CAMP_DECK = [c.id for c in CARDS if c.arena == 0]
assert len(TRAINING_CAMP_DECK) == 8

# Towers also scale with KING level, which is separate from card levels and
# starts at 1 on a fresh account.                            CALIBRATE
KING_HP_L1 = 2400
PRINCESS_HP_L1 = 1400
PRINCESS_DAMAGE_L1 = 50
PRINCESS_HIT_SPEED = 0.8
PRINCESS_RANGE = 7.5


def stat_at_level(base: float, level: int) -> int:
    """HP or damage at a given card level. Level 1 is the base."""
    if not 1 <= level <= MAX_LEVEL:
        raise ValueError(f"level {level} outside 1..{MAX_LEVEL}")
    return round(base * LEVEL_SCALE ** (level - 1))


def max_hp(card_id: int, level: int = START_LEVEL) -> int:
    """Max HP of one unit of this card at this level. Perception multiplies
    the health-bar fraction by this to recover absolute HP, so getting the
    level right matters as much as getting the card right."""
    return stat_at_level(BY_ID[card_id].hp, level)


def damage(card_id: int, level: int = START_LEVEL) -> int:
    return stat_at_level(BY_ID[card_id].damage, level)


def tower_hp(king_level: int = START_LEVEL, king: bool = False) -> int:
    return stat_at_level(KING_HP_L1 if king else PRINCESS_HP_L1, king_level)


if __name__ == "__main__":
    print(f"{N_CARDS} cards; training-camp deck = {len(TRAINING_CAMP_DECK)} cards\n")
    print(f"{'':2s} {'name':16s} {'cost':4s} {'kind':9s} {'rarity':7s} "
          f"{'lvl1 hp':>7s} {'lvl11':>6s}  arena")
    for c in CARDS:
        print(f"{c.id:2d} {c.name:16s} {c.cost:<4d} {c.kind.value:9s} "
              f"{c.rarity.value:7s} {c.hp:7d} {stat_at_level(c.hp, 11):6d}  "
              f"{c.arena}  {'anti-air' if c.hits_air else ''}")
    print(f"\nlevel scaling: lvl1 x1.00, lvl5 x{LEVEL_SCALE**4:.2f}, "
          f"lvl11 x{LEVEL_SCALE**10:.2f}, lvl14 x{LEVEL_SCALE**13:.2f}")
    print(f"princess tower at king level 1: {tower_hp(1)} HP")
