r"""What the opponent has played, worked out from the units we see appear.

A card becomes several bodies, buildings release more, and a unit lost behind
another comes back as a "new" one. So a new enemy unit is charged to the
opponent's elixir only when nothing already explains it.
"""
import numpy as np

from cards import BY_ID, BY_NAME, COSTS

SAME_PLAY_S, SAME_PLAY_TILES = 2.5, 4.5     # bodies of one card land together
LOST_S, LOST_TILES = 5.0, 4.0               # a unit that vanished and came back
REPLAY_S = 7.0                              # the same card cannot return this soon
SLACK = 1.0
RED_MIN = 3                                 # enemy badge readings before a play is believed
DEPLOY_LINE = 15.5                          # they cannot place troops on our side

RELEASES = {                                # building or carrier -> what comes out
    "Goblin Hut": ("Spear Goblins", "Goblins"), "Goblin Cage": ("Lumberjack",),
    "Tombstone": ("Skeletons",), "Barbarian Hut": ("Barbarians",), "Furnace": ("Fire Spirit",),
    "Witch": ("Skeletons",), "Night Witch": ("Bats",), "Golem": ("Ice Golem",), "Lava Hound": ("Minions",),
    "Battle Ram": ("Barbarians",), "Goblin Drill": ("Goblins",), "Goblin Giant": ("Spear Goblins",),
    "Skeleton King": ("Skeletons",), "Graveyard": ("Skeletons",), "Goblin Barrel": ("Goblins",),
    "Barbarian Barrel": ("Barbarians",),
}
_SOURCE = {}
for _s, _cs in RELEASES.items():
    for _c in _cs:
        if _c in BY_NAME and _s in BY_NAME:
            _SOURCE.setdefault(BY_NAME[_c].id, []).append(BY_NAME[_s].id)


class PlayWatcher:
    """Feed it every tick's named units; it tells the OpponentModel."""

    def __init__(self):
        self.known = {}             # track id -> dict(card, x, y, t)
        self.plays = []             # dict(card, t, x, y, n)

    def update(self, tracked, t, model, our_side_open=False):
        """`tracked`: [(Unit, Track)] from Tracker.units. -> new plays."""
        new = []
        for u, k in tracked:
            if u.team != -1:
                continue
            model.support[u.card_id] = model.support.get(u.card_id, 0) + 1
            if k.id in self.known:
                self.known[k.id].update(card=u.card_id, x=u.x, y=u.y, t=t)
                if u.level and u.card_id not in model.levels:
                    model.levels[u.card_id] = u.level
                continue
            if k.red < RED_MIN:
                continue                # a badge borrowed from a neighbour, perhaps
            # Our estimate of their elixir is an upper bound (their spells go
            # unseen), so a card they could not afford was not just played. Ask
            # again next frame: by then a real one has settled its name.
            if COSTS[u.card_id] > model.elixir + SLACK:
                continue
            here = dict(card=u.card_id, x=u.x, y=u.y, t=t)
            why = self._explained(u, k, our_side_open)
            self.known[k.id] = here
            if why is None:
                p = dict(card=u.card_id, t=k.t0, x=u.x, y=u.y, n=1)
                self.plays.append(p)
                model.observe_play(k.t0, u.card_id, u.level)
                new.append(p)
        return new

    def _explained(self, u, k, our_side_open):
        near = lambda d, r: np.hypot(d["x"] - u.x, d["y"] - u.y) <= r
        count = BY_ID[u.card_id].count
        for p in reversed(self.plays):
            if p["card"] == u.card_id and k.t0 - p["t"] < REPLAY_S:
                if count > 1 and k.t0 - p["t"] < SAME_PLAY_S and near(p, SAME_PLAY_TILES):
                    p["n"] += 1
                return "same play"
        for d in self.known.values():
            if d["card"] == u.card_id and k.t0 - d["t"] < LOST_S and near(d, LOST_TILES):
                return "seen before"
            if d["card"] in _SOURCE.get(u.card_id, ()) and k.t0 - d["t"] < LOST_S and near(d, 5.0):
                return "released"
        if k.y - k.vy * (k.t - k.t0) > DEPLOY_LINE + 2 and not our_side_open:
            return "appeared on our side"
        return None
