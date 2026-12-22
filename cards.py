"""The card table: the 12 Arena 1 cards by hand, then every other card.

Training Camp (the 8 you start with, and a legal deck on its own):
    Knight, Archers, Arrows, Giant, Musketeer, Mini P.E.K.K.A, Fireball, Minions
Arena 1 / Goblin Stadium unlocks:
    Spear Goblins, Goblins, Goblin Hut, Goblin Cage

Nothing else goes in here until the whole pipeline works end to end -- see
ROADMAP.md, "scope creep" under Risks.

LEVELS. Card levels are shared across rarities but each rarity *starts* at a
different number, so that equal-level cards are equally strong:

    common 1, rare 3, epic 6, legendary 9, champion 11

So the stats below are each card's value AT ITS OWN STARTING LEVEL -- a
common's level 1 and a rare's level 3 -- and scaling is
base * 1.1^(level - starting_level), not 1.1^(level - 1). Getting this wrong
inflates every rare by 1.1^3 = 33%, and a fresh account's level-11 lookups
would be off by 2.59x in the other direction.

All numbers are approximate and marked CALIBRATE: they get fitted from
recorded match data in Phase 2.5. They exist so the simulator and the
perception layer have something to multiply the health-bar fraction by.
"""

from dataclasses import dataclass
from enum import Enum

LEVEL_SCALE = 1.1       # +10% per level, compounding
MAX_LEVEL = 16


class Kind(Enum):
    TROOP = "troop"
    SPELL = "spell"
    BUILDING = "building"


class Rarity(Enum):
    COMMON = "common"
    RARE = "rare"
    EPIC = "epic"
    LEGENDARY = "legendary"
    CHAMPION = "champion"


# The level each rarity is unlocked at. Levels are normalised across rarities:
# a rare at 3 is as strong as a common at 1, which is why they share a scale.
STARTING_LEVEL = {
    Rarity.COMMON: 1,
    Rarity.RARE: 3,
    Rarity.EPIC: 6,
    Rarity.LEGENDARY: 9,
    Rarity.CHAMPION: 11,
}


@dataclass(frozen=True)
class Card:
    id: int
    name: str
    cost: int
    kind: Kind
    rarity: Rarity
    count: int          # units spawned per deploy (Archers=2, Goblins=3, ...)
    hp: int             # per unit AT ITS STARTING LEVEL; 0 for spells  CALIBRATE
    damage: int         # per hit per unit AT ITS STARTING LEVEL        CALIBRATE
    hits_air: bool      # can it target air units
    is_air: bool        # is it itself an air unit
    speed: float        # tiles/sec: 0.6 slow .. 1.2 very fast   CALIBRATE
    range_tiles: float  # 0.8 = melee                            CALIBRATE
    hit_speed: float    # seconds between hits                   CALIBRATE
    lifetime: float = 0.0   # buildings only, seconds            CALIBRATE
    arena: int = 0          # 0 = training camp, 1 = Goblin Stadium, 2 = later
    engine_id: int = -1     # the battle engine's id for this card
    splash: bool = False    # its attack hits an area
    buildings_only: bool = False   # walks past troops (Giant, Hog Rider)

    @property
    def start_level(self) -> int:
        """The level this card is unlocked at: 1 for commons, 3 for rares.
        A fresh account owns every card at exactly this level."""
        return STARTING_LEVEL[self.rarity]


# Stats checked against the Clash Royale wiki (Dec 2026): its level-11
# values scaled by 1.1^(level-11) to each card's starting level. Speeds keep
# this project's scale, where Medium (60) = 0.8 tiles/s.
# fmt: off
CARDS = [
    # --- Training Camp (arena 0) -------------------------------------------
    #     id  name            cost  kind          rarity         cnt   hp  dmg   air  isair spd  rng  hitspd
    Card(  0, "Knight",          3, Kind.TROOP,    Rarity.COMMON,  1,  690,  75, False, False, 0.8, 0.8, 1.2),
    Card(  1, "Archers",         3, Kind.TROOP,    Rarity.COMMON,  2,  117,  43,  True, False, 0.8, 5.0, 0.9),
    Card(  2, "Arrows",          3, Kind.SPELL,    Rarity.COMMON,  0,    0, 144,  True, False, 0.0, 0.0, 0.0),
    Card(  3, "Giant",           5, Kind.TROOP,    Rarity.RARE,    1, 1851, 118, False, False, 0.6, 1.2, 1.5),
    Card(  4, "Musketeer",       4, Kind.TROOP,    Rarity.RARE,    1,  340, 103,  True, False, 0.8, 6.0, 1.0),
    Card(  5, "Mini P.E.K.K.A",  4, Kind.TROOP,    Rarity.RARE,    1,  648, 352, False, False, 1.2, 0.8, 1.6),
    Card(  6, "Fireball",        4, Kind.SPELL,    Rarity.RARE,    0,    0, 325,  True, False, 0.0, 0.0, 0.0),
    Card(  7, "Minions",         3, Kind.TROOP,    Rarity.COMMON,  3,   89,  41,  True,  True, 1.2, 2.5, 1.2),
    # --- Arena 1, Goblin Stadium ------------------------------------------
    Card(  8, "Spear Goblins",   2, Kind.TROOP,    Rarity.COMMON,  3,   52,  24,  True, False, 1.2, 5.0, 1.3, 0.0, 1),
    Card(  9, "Goblins",         2, Kind.TROOP,    Rarity.COMMON,  4,   79,  47, False, False, 1.2, 0.8, 1.1, 0.0, 1),
    Card( 10, "Goblin Hut",      5, Kind.BUILDING, Rarity.RARE,    1,  500,   0, False, False, 0.0, 0.0, 4.9, 40.0, 1),
    Card( 11, "Goblin Cage",     4, Kind.BUILDING, Rarity.RARE,    1,  560,   0, False, False, 0.0, 0.0, 0.0, 30.0, 1),
]
# fmt: on

# Real walking speeds, measured on our own recordings of 2026-12-10/11: Medium
# 1.18 tiles/s (183 walks), Slow 0.93 (31), Fast 1.79 (7). The table above was
# written on a scale where Medium = 0.8, about 1.5x too slow, which made the
# planner believe it had half again as long to answer a push as it really has.
SPEED_FIX = 1.5

# Every other card, from the battle engine's level-11 table (cards_full.json,
# built by tools/make_catalog.py). Ids 0-11 above never move: logs, templates
# and labels refer to them.
ENGINE_NAME = {"Mini P.E.K.K.A": "Mini PEKKA"}
ENGINE_TILE = 19 / 21       # the engine's arena is 21 tiles between princess towers, the real one 19
SPLASH = {"Valkyrie", "Bomber", "Wizard", "Baby Dragon", "Bowler", "Executioner", "Mega Knight",
          "Dark Prince", "Witch", "Ice Wizard", "Princess", "Bomb Tower", "Skeleton Dragons",
          "Firecracker", "Magic Archer", "Fire Spirit", "Ice Spirit", "Mortar", "Sparky",
          "Royal Ghost", "Goblin Demolisher", "Furnace", "Giant Skeleton", "Electro Dragon"}


def _full_roster(first):
    import dataclasses
    import json
    import pathlib
    rows = {r["name"]: r for r in json.load(open(pathlib.Path(__file__).parent / "cards_full.json"))}
    out = []
    for c in first:
        r = rows.pop(ENGINE_NAME.get(c.name, c.name))
        fix = dict(speed=round(c.speed * SPEED_FIX, 2), engine_id=r["engine_id"], buildings_only=r["buildings_only"])
        if c.kind is Kind.BUILDING:         # Goblin Hut and Cage changed in the 2025 balance updates
            fix.update(cost=r["cost"], hp=round(r["hp"] * LEVEL_SCALE ** (c.start_level - 11)), lifetime=30.0)
        out.append(dataclasses.replace(c, **fix))
    for r in sorted(rows.values(), key=lambda r: r["engine_id"]):
        rar = Rarity(r["rarity"])
        down = LEVEL_SCALE ** (STARTING_LEVEL[rar] - 11)        # level 11 -> starting level
        out.append(Card(len(out), r["name"], r["cost"], Kind(r["kind"]), rar, r["count"],
                        round(r["hp"] * down), round(r["damage"] * down), r["hits_air"], r["is_air"],
                        round(r["speed"] * ENGINE_TILE, 2), r["range"], r["hit_speed"],
                        30.0 if r["kind"] == "building" else 0.0, 2, r["engine_id"],
                        r["name"] in SPLASH, r["buildings_only"]))
    return out


CARDS = _full_roster(CARDS)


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

# The level a fresh account owns each card at: commons 1, rares 3.
START_LEVELS = [c.start_level for c in CARDS]

# Towers scale with KING level, which is separate from card levels and starts
# at 1. These are the level-1 values.                         CALIBRATE
KING_HP_L1 = 2400
PRINCESS_HP_L1 = 1400
PRINCESS_DAMAGE_L1 = 50
PRINCESS_HIT_SPEED = 0.8
PRINCESS_RANGE = 7.5


def scale(base: float, level: int, start_level: int) -> int:
    """HP or damage at `level`, given a base measured at `start_level`."""
    if not start_level <= level <= MAX_LEVEL:
        raise ValueError(
            f"level {level} outside {start_level}..{MAX_LEVEL} for this rarity")
    return round(base * LEVEL_SCALE ** (level - start_level))


def card_level_or_start(card_id: int, level: int = None) -> int:
    """`None` means 'whatever a fresh account has', which is rarity-dependent."""
    c = BY_ID[card_id]
    if level is None:
        return c.start_level
    # A level outside the card's range means the eyes misnamed the card or
    # misread its badge (live, 2026-12-22: a level-5 badge on a card that
    # starts at 9 crashed a match). Use the nearest possible level.
    return int(min(max(level, c.start_level), MAX_LEVEL))


def max_hp(card_id: int, level: int = None) -> int:
    """Max HP of one unit of this card at this level. Perception multiplies
    the health-bar fraction by this to recover absolute HP, so getting the
    level right matters as much as getting the card right."""
    c = BY_ID[card_id]
    return scale(c.hp, card_level_or_start(card_id, level), c.start_level)


def damage(card_id: int, level: int = None) -> int:
    c = BY_ID[card_id]
    return scale(c.damage, card_level_or_start(card_id, level), c.start_level)


def tower_hp(king_level: int = 1, king: bool = False) -> int:
    """Towers are their own scale: king level starts at 1 regardless."""
    return scale(KING_HP_L1 if king else PRINCESS_HP_L1, king_level, 1)


if __name__ == "__main__":
    print(f"{N_CARDS} cards; training-camp deck = {len(TRAINING_CAMP_DECK)} cards\n")
    print(f"{'':2s} {'name':16s} {'cost':4s} {'kind':9s} {'rarity':7s} "
          f"{'start':>5s} {'base hp':>7s} {'@lvl11':>6s}  arena")
    for c in CARDS:
        print(f"{c.id:2d} {c.name:16s} {c.cost:<4d} {c.kind.value:9s} "
              f"{c.rarity.value:7s} {c.start_level:5d} {c.hp:7d} "
              f"{max_hp(c.id, 11):6d}  {c.arena}  "
              f"{'anti-air' if c.hits_air else ''}")
    print("\nfresh account: commons at level 1, rares at level 3 -- equal "
          "strength,\nso a level-3 Giant has exactly its base stats, not 1.33x them.")
    print(f"levels to 11: common +10 steps x{LEVEL_SCALE**10:.2f}, "
          f"rare +8 steps x{LEVEL_SCALE**8:.2f}")
    print(f"princess tower at king level 1: {tower_hp(1)} HP")
