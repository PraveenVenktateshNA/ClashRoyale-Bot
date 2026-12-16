r"""One unit, followed over time.

A single frame is wrong often: a name flickers, a badge is hidden behind
another unit, a box is missed for a moment. A unit's name and side never
change during its life, so every sighting is a vote and the unit's answer is
what all of them say together.

    in    sightings: {"x", "y" (tiles), "logp": {card: log prob}, "badge":
          -1 / +1 / 0 (none seen), "hp" or None, "level" or None}
    out   Units, plus `unknown` ones we are sure exist but cannot name
"""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from cards import BY_ID
from state import Unit

MATCH_TILES = 1.6           # a sighting this close to the predicted place is the same unit
COAST = 0.9                 # seconds a unit is kept without being seen
CONFIRM = 2                 # sightings before anyone acts on it
ENEMY_BADGE = 2.2           # log-odds one badge reading carries
NO_BADGE = 0.35             # no badge: ours and unhurt, or hidden. Weak.
FLOOR = np.log(1e-3)        # one wild reading cannot veto a name
FADE = 0.85                 # per sighting: about the last 6 count
NAME_SURE = 0.45            # share of the belief the best name needs


@dataclass
class Track:
    id: int
    x: float
    y: float
    t0: float
    t: float                        # last time it was seen
    vx: float = 0.0
    vy: float = 0.0
    n: int = 0
    seen: float = 0.0               # sightings, with old ones faded
    side: float = 0.0               # log-odds that it is ours
    badges: int = 0
    red: int = 0
    names: Counter = field(default_factory=Counter)     # card -> summed log prob
    junk: float = 0.0               # sum of P(not a unit)
    hp: float = 1.0
    levels: Counter = field(default_factory=Counter)

    @property
    def team(self):
        return +1 if self.side >= 0 else -1

    def belief(self, allowed=None):
        """-> (card, share). `allowed` limits names, e.g. ours to our deck."""
        items = {c: v for c, v in self.names.items() if allowed is None or c in allowed}
        if not items:
            return None, 0.0
        ks = list(items)
        # readings a quarter second apart are not independent: temper them
        v = np.array([items[k] for k in ks]) / max(1.0, self.seen ** 0.5)
        p = np.exp(v - v.max())
        p /= p.sum()
        i = int(p.argmax())
        return ks[i], float(p[i])

    @property
    def level(self):
        return self.levels.most_common(1)[0][0] if self.levels else None


class Tracker:
    def __init__(self, own_deck=None):
        self.own = set(own_deck) if own_deck else None
        self.tracks = []
        self.next = 0

    def update(self, sightings, t):
        pred = [(k.x + k.vx * min(t - k.t, COAST), k.y + k.vy * min(t - k.t, COAST)) for k in self.tracks]
        pairs = []
        if sightings and self.tracks:
            cost = np.full((len(sightings), len(self.tracks)), 1e3)
            for i, s in enumerate(sightings):
                for j, (k, (px, py)) in enumerate(zip(self.tracks, pred)):
                    d = float(np.hypot(s["x"] - px, s["y"] - py))
                    if d > MATCH_TILES:
                        continue
                    flip = s["badge"] != 0 and k.badges >= 2 and s["badge"] != k.team
                    same = sum(np.exp(v) * np.exp(k.names.get(c, FLOOR * k.seen) / max(1.0, k.seen))
                               for c, v in s["logp"].items())
                    cost[i, j] = d + (1.2 if flip else 0.0) + 0.8 * (1 - min(1.0, same))
            while cost.min() < 1e3:             # nearest pair first
                i, j = np.unravel_index(int(cost.argmin()), cost.shape)
                pairs.append((int(i), int(j)))
                cost[i, :] = cost[:, j] = 1e3
        got = {i: j for i, j in pairs}
        for i, s in enumerate(sightings):
            if i in got:
                k = self.tracks[got[i]]
                dt = max(1e-3, t - k.t)
                if dt < 1.5:
                    a = min(1.0, dt / 0.5)      # about half a second of smoothing
                    k.vx += a * (float(np.clip((s["x"] - k.x) / dt, -3, 3)) - k.vx)
                    k.vy += a * (float(np.clip((s["y"] - k.y) / dt, -3, 3)) - k.vy)
                k.x, k.y, k.t = s["x"], s["y"], t
            else:
                k = Track(self.next, s["x"], s["y"], t, t)
                self.next += 1
                self.tracks.append(k)
            k.n += 1
            k.side = float(np.clip(k.side + (s["badge"] * ENEMY_BADGE if s["badge"] else NO_BADGE), -9, 9))
            k.badges += s["badge"] != 0
            k.red += s["badge"] == -1
            k.junk += s.get("junk", 0.0)
            # Old votes fade: when one unit dies where another walks past, the
            # track carries on with the newcomer and must learn its name.
            k.seen = k.seen * FADE + 1
            for c in set(k.names) | set(s["logp"]):
                old = k.names[c] * FADE if c in k.names else FLOOR * (k.seen - 1)
                k.names[c] = old + max(FLOOR, s["logp"].get(c, FLOOR))
            if s.get("hp") is not None:
                k.hp = s["hp"] if k.n == 1 else 0.5 * k.hp + 0.5 * s["hp"]
            if s.get("level"):
                k.levels[s["level"]] += 1
        self.tracks = [k for k in self.tracks if t - k.t <= COAST]

    def real(self, k):
        """Seen enough, and more likely a unit than scenery."""
        return k.n >= CONFIRM and k.junk / k.n < 0.5

    def units(self, t):
        """-> [(Unit, Track)] for units we can name."""
        out = []
        for k in self.tracks:
            if not self.real(k):
                continue
            card, share = k.belief(self.own if k.team == +1 else None)
            # an enemy we have surely seen but cannot surely name still has to
            # be answered: go with the best guess
            if card is None or (share < NAME_SURE and k.badges < 2):
                continue
            out.append((Unit(card, k.team, float(np.clip(k.x, 0, 17)), float(np.clip(k.y, 0, 31)),
                             float(np.clip(k.hp, 0.02, 1)), k.level), k))
        return out

    def unknown(self):
        return [k for k in self.tracks if self.real(k)
                and k.belief(self.own if k.team == +1 else None)[1] < NAME_SURE]

    def describe(self, t):
        return [[BY_ID[u.card_id].name, u.team, round(u.x, 2), round(u.y, 2), round(u.hp_frac, 2), u.level, k.id]
                for u, k in self.units(t)]
