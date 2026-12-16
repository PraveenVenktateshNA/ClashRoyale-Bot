r"""The real account: the actual deck and the actual card levels.

Everything else in this project works with START_LEVELS -- the levels a brand
new account has. This file is the one place that records what *our* account
actually holds, so the simulator, the planner and (later) training all run
against the real thing instead of an idealised fresh account.

LEVELS ARE NOT COMPARABLE ACROSS RARITIES. A level-3 common and a level-3 rare
are not equally strong: the common has had two upgrades, the rare has had
none. What matters is UPGRADE STEPS ABOVE THE CARD'S OWN STARTING LEVEL, which
is what `steps()` reports and what the network is fed.

Read from session 20261211-005658, where the game prints each card's level as
it lands.
Update this when cards are upgraded -- it is a fact about the account, not a
tuning knob.
"""

from cards import (BY_NAME, CARDS, MAX_LEVEL, N_CARDS, START_LEVELS,
                   damage, max_hp)

# What the account owns, by name. These are raw in-game level numbers, the
# ones printed on the card.
MY_LEVELS = {
    "Knight":          3,
    "Archers":         6,
    "Minions":         4,
    "Arrows":          6,
    "Fireball":        6,
    "Giant":           3,
    "Musketeer":       6,
    "Mini P.E.K.K.A":  6,
}

# King Tower level, which scales all three towers and is separate from card
# levels. The two Princess ("Archer") towers share the King's level rather
# than having their own, which is why one number covers all three.
# Read off the tower badges in session 20261211-005658: King 4, princess 4.
KING_LEVEL = 4

# The deck in play. These eight are the Training Camp cards, which are a legal
# deck on their own -- no Goblin Stadium unlocks needed.
DECK = [BY_NAME[n].id for n in MY_LEVELS]

assert len(DECK) == 8, "a Clash Royale deck is exactly 8 cards"


def levels() -> list:
    """-> a list of levels indexed by card id, as `Sim` and `State`
    want it. Cards we do not own sit at their starting level; they are not in
    the deck, so the value only matters if one is ever added."""
    out = list(START_LEVELS)
    for name, lvl in MY_LEVELS.items():
        card = BY_NAME[name]
        if not card.start_level <= lvl <= MAX_LEVEL:
            raise ValueError(
                f"{name} is {card.rarity.value}, so it starts at level "
                f"{card.start_level} and cannot be level {lvl}")
        out[card.id] = lvl
    return out


def steps(name: str) -> int:
    """Upgrades above this card's own starting level. This is the honest
    measure of how strong a card is relative to a fresh account."""
    card = BY_NAME[name]
    return MY_LEVELS[card.name] - card.start_level


def total_steps() -> int:
    return sum(steps(n) for n in MY_LEVELS)


if __name__ == "__main__":
    from cards import tower_hp
    lv = levels()
    print(f"King Tower level {KING_LEVEL}: king {tower_hp(KING_LEVEL, king=True)} HP, "
          f"each princess tower {tower_hp(KING_LEVEL)} HP\n")
    print(f"Goblin Stadium, 0 trophies.  {total_steps()} upgrades above a "
          f"fresh account, across {len(MY_LEVELS)} cards.\n")
    print(f"{'card':16s} {'rarity':7s} {'lvl':>3s} {'starts':>6s} "
          f"{'steps':>5s} {'HP':>6s} {'vs fresh':>8s} {'dmg':>5s}")
    for name in MY_LEVELS:
        c = BY_NAME[name]
        s = steps(name)
        hp, hp0 = max_hp(c.id, lv[c.id]), max_hp(c.id)
        dm = damage(c.id, lv[c.id])
        gain = f"+{(hp / hp0 - 1) * 100:.0f}%" if hp0 and s else "  --"
        print(f"{name:16s} {c.rarity.value:7s} {lv[c.id]:3d} "
              f"{c.start_level:6d} {s:5d} {hp:6d} {gain:>8s} {dm:5d}")

    print(f"\nupgraded: "
          f"{', '.join(f'{n} +{steps(n)}' for n in MY_LEVELS if steps(n))}")
    print(f"at base:  "
          f"{', '.join(n for n in MY_LEVELS if not steps(n))}")
