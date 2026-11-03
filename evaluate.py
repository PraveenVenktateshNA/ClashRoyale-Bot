r"""Measure policies against each other in the simulator.

A win rate from 20 matches is noise: at a true 50% the 95% interval is about
+-22 points. This reports a Wilson interval so a claim like "the bot beats
random" is backed by a number rather than a vibe.
"""

import math
import time

import numpy as np

from sim import Sim, random_policy
from state import NOOP


def wilson(wins: float, n: int, z: float = 1.96):
    """95% CI for a win rate. Draws count as half a win."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, centre - half), min(1.0, centre + half)


def duel(p1, p2, n: int = 200, seed0: int = 0, swap: bool = True,
         levels1=None, levels2=None, deck1=None, deck2=None):
    """Play n matches, half with sides swapped so a side bias cannot be
    mistaken for skill.

    `levels1`/`levels2` and `deck1`/`deck2` belong to the POLICIES, not to the
    arena ends: they swap along with the sides, so a level advantage follows
    the policy it belongs to instead of leaking into the side-bias control."""
    score = 0.0
    tally = {"win": 0, "loss": 0, "draw": 0}
    crowns_for = crowns_against = 0
    t0 = time.perf_counter()
    for i in range(n):
        flip = swap and i % 2 == 1
        a, b = (p2, p1) if flip else (p1, p2)
        la, lb = (levels2, levels1) if flip else (levels1, levels2)
        da, db = (deck2, deck1) if flip else (deck1, deck2)
        sim = Sim(seed=seed0 + i, levels1=la, levels2=lb, deck1=da, deck2=db)
        while not sim.over:
            sim.step(a(sim, +1), b(sim, -1))
        res, c1, c2 = sim.result()[:3]
        if flip:
            res, c1, c2 = -res, c2, c1
        crowns_for += c1
        crowns_against += c2
        if res > 0:
            tally["win"] += 1
            score += 1
        elif res < 0:
            tally["loss"] += 1
        else:
            tally["draw"] += 1
            score += 0.5
    elapsed = time.perf_counter() - t0
    p, lo, hi = wilson(score, n)
    return {
        "n": n, "winrate": p, "ci": (lo, hi), **tally,
        "crowns": (crowns_for, crowns_against),
        "secs": elapsed, "matches_per_min": n / elapsed * 60,
    }


def report(name: str, r: dict):
    lo, hi = r["ci"]
    print(f"{name:34s} {r['winrate']*100:5.1f}%  "
          f"[{lo*100:4.1f}, {hi*100:4.1f}]  "
          f"{r['win']:3d}W {r['loss']:3d}L {r['draw']:3d}D  "
          f"crowns {r['crowns'][0]}-{r['crowns'][1]}  "
          f"{r['matches_per_min']:.0f} m/min")


if __name__ == "__main__":
    import scripted

    rng = np.random.default_rng(0)
    nothing = lambda s, t: NOOP
    rand = lambda s, t: random_policy(s, t, rng, p_play=0.05)
    bot = scripted.policy

    print(f"{'matchup':34s} {'winrate':>7s}  {'95% CI':>12s}\n" + "-" * 86)
    report("scripted vs do-nothing", duel(bot, nothing, n=100))
    report("scripted vs random", duel(bot, rand, n=200))
    report("random vs do-nothing", duel(rand, nothing, n=100))
    report("scripted vs scripted (sanity)", duel(bot, bot, n=100))
