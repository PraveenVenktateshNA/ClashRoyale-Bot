"""Arena 1 card table.

Scope is frozen at the 14 cards available in Arena 1 (Goblin Stadium) plus the
starter cards. Nothing gets added here until the whole pipeline works end to
end -- see ROADMAP.md, "scope creep" under Risks.

HP / damage numbers are approximate King-level-9 values and are marked
CALIBRATE: they get fitted from recorded match data in Phase 2.5, not trusted
as-is. They exist so the simulator and the perception layer have *something*
to multiply the health-bar fraction by.
"""

from dataclasses import dataclass
from enum import Enum


class Kind(Enum):
    TROOP = "troop"
    SPELL = "spell"
    BUILDING = "building"


@dataclass(frozen=True)
class Card:
    id: int
    name: str
    cost: int
    kind: Kind
    count: int          # units spawned per deploy (Archers=2, Goblins=3, ...)
    hp: int             # per unit; 0 for spells          CALIBRATE
    damage: int         # per hit per unit                CALIBRATE
    hits_air: bool      # can it target air units
    is_air: bool        # is it itself an air unit
    speed: float        # tiles/sec: 0.6 slow .. 1.2 very fast  CALIBRATE
    range_tiles: float  # 0.8 = melee                     CALIBRATE
    lifetime: float = 0.0  # buildings only, seconds       CALIBRATE


# fmt: off
CARDS = [
    #     id  name            cost  kind            cnt   hp  dmg   air  isair spd  rng
    Card(  0, "Knight",          3, Kind.TROOP,       1, 1400, 160, False, False, 0.8, 0.8),
    Card(  1, "Archers",         3, Kind.TROOP,       2,  250,  42,  True, False, 0.8, 5.0),
    Card(  2, "Bomber",          2, Kind.TROOP,       1,  220,  130, False, False, 0.8, 4.5),
    Card(  3, "Arrows",          3, Kind.SPELL,       0,    0, 240,  True, False, 0.0, 0.0),
    Card(  4, "Giant",           5, Kind.TROOP,       1, 3300, 220, False, False, 0.6, 0.8),
    Card(  5, "Musketeer",       4, Kind.TROOP,       1,  720, 180,  True, False, 0.8, 6.0),
    Card(  6, "Mini P.E.K.K.A",  4, Kind.TROOP,       1, 1400, 680, False, False, 1.0, 0.8),
    Card(  7, "Minions",         3, Kind.TROOP,       3,  200,  90,  True,  True, 1.2, 1.6),
    Card(  8, "Goblins",         2, Kind.TROOP,       3,  200, 120, False, False, 1.2, 0.8),
    Card(  9, "Spear Goblins",   2, Kind.TROOP,       3,  150,  50,  True, False, 1.2, 5.0),
    Card( 10, "Goblin Hut",      5, Kind.BUILDING,    1, 1000,   0, False, False, 0.0, 0.0, 40.0),
    Card( 11, "Goblin Cage",     4, Kind.BUILDING,    1, 1000,   0, False, False, 0.0, 0.0, 30.0),
    Card( 12, "Fireball",        4, Kind.SPELL,       0,    0, 690,  True, False, 0.0, 0.0),
    Card( 13, "Prince",          5, Kind.TROOP,       1, 1600, 330, False, False, 1.0, 0.8),
]
# fmt: on

N_CARDS = len(CARDS)
BY_NAME = {c.name: c for c in CARDS}
BY_ID = {c.id: c for c in CARDS}

assert [c.id for c in CARDS] == list(range(N_CARDS)), "card ids must be dense 0..N-1"

COSTS = [c.cost for c in CARDS]
IS_SPELL = [c.kind is Kind.SPELL for c in CARDS]
IS_BUILDING = [c.kind is Kind.BUILDING for c in CARDS]

# Tower stats, also CALIBRATE.
KING_HP = 2400
PRINCESS_HP = 1400


def max_hp(card_id: int) -> int:
    """Max HP of one unit of this card. Perception multiplies the health-bar
    fraction by this to recover absolute HP."""
    return BY_ID[card_id].hp


if __name__ == "__main__":
    print(f"{N_CARDS} cards, total deck cost if all played: {sum(COSTS)}")
    for c in CARDS:
        print(f"  {c.id:2d} {c.name:16s} {c.cost} elixir  {c.kind.value:8s} "
              f"x{c.count} hp={c.hp:5d} {'anti-air' if c.hits_air else ''}")
