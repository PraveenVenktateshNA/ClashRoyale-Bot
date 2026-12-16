r"""Build cards_full.json: the stats of every card, from the engine's own table.

    python tools_make_catalog.py third_party/ClashRoyaleAi/docs/CARDS.md

Source: ClashRoyaleEnv (MIT, github.com/itzik123/ClashRoyaleAi), whose table is
generated from the values its battles are played with. Values are level 11.
Evolutions and Heroes are left out: a detection of one maps to its base card.
"""
import json
import re
import sys

COMMON = {"Knight", "Archers", "Arrows", "Goblins", "Bomber", "Barbarians", "Skeletons", "Cannon", "Zap",
          "Minions", "Minion Horde", "Spear Goblins", "Bats", "Royal Giant", "Elite Barbarians", "Tesla",
          "Mortar", "Fire Spirit", "Ice Spirit", "Electro Spirit", "Firecracker", "Skeleton Dragons",
          "Goblin Gang", "Rascals", "Royal Recruits", "Giant Snowball", "Royal Delivery", "Skeleton Barrel",
          "Berserker"}
RARE = {"Giant", "Mini PEKKA", "Musketeer", "Fireball", "Valkyrie", "Wizard", "Hog Rider", "Bomb Tower",
        "Inferno Tower", "Rocket", "Ice Golem", "Mega Minion", "Battle Healer", "Furnace", "Flying Machine",
        "Zappies", "Three Musketeers", "Battle Ram", "Royal Hogs", "Dart Goblin", "Goblin Hut", "Barbarian Hut",
        "Tombstone", "Goblin Cage", "Elixir Collector", "Earthquake", "Heal Spirit", "Elixir Golem",
        "Goblin Demolisher"}
LEGENDARY = {"Lumberjack", "The Log", "Ice Wizard", "Electro Wizard", "Royal Ghost", "Mega Knight", "Bandit",
             "Miner", "Fisherman", "Inferno Dragon", "Night Witch", "Phoenix", "Sparky", "Princess",
             "Magic Archer", "Mother Witch", "Ram Rider", "Lava Hound", "Graveyard", "Goblin Machine",
             "Spirit Empress"}
CHAMPION = {"Mighty Miner", "Golden Knight", "Skeleton King", "Archer Queen", "Monk", "Little Prince",
            "Goblinstein", "Boss Bandit"}


def rarity(name):
    for label, names in (("common", COMMON), ("rare", RARE), ("legendary", LEGENDARY), ("champion", CHAMPION)):
        if name in names:
            return label
    return "epic"


def num(text):
    m = re.search(r"\d+(?:\.\d+)?", text)
    return float(m.group()) if m else 0.0


def rows(path):
    section = None
    for line in open(path):
        if line.startswith("## "):
            section = line.strip("# \n")
        c = [x.strip() for x in line.strip().strip("|").split("|")]
        if section != "Cards" or len(c) < 12 or not c[0].isdigit():
            continue
        if "Hero" in c[11] or c[1] == "Mirror":
            continue
        hits = re.search(r"x (\d+)", c[6])
        ramp = re.search(r"to (\d+)", c[6])
        shield = re.search(r"\+ (\d+) shield", c[5])
        spell = c[3] == "Spell"
        yield {
            "engine_id": int(c[0]), "name": c[1], "cost": int(num(c[2])),
            "kind": c[3].split(",")[0].lower(), "rarity": rarity(c[1]),
            "count": 0 if spell else int(sum(int(n) for n in re.findall(r"\d+", c[4].split("(")[0])) or 1),
            "hp": int(num(c[5])) + (int(shield.group(1)) if shield else 0),
            "damage": int(num(c[6]) * (int(hits.group(1)) if hits else 1)) if not ramp
            else int((num(c[6]) + int(ramp.group(1))) / 2),
            "hit_speed": 0.0 if spell else num(c[7]),
            "range": num(c[8]), "speed": num(c[9]),
            "is_air": "flying" in c[3], "hits_air": c[10].startswith("Air"),
            "buildings_only": c[10] == "Buildings",
        }


if __name__ == "__main__":
    out = list(rows(sys.argv[1]))
    json.dump(out, open("cards_full.json", "w"), indent=0)
    print(len(out), "cards")
