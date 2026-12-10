r"""Rollout planner: Track A-and-a-half.

The scripted bot scores a placement by a hand-written rule ("counter the Giant
with Mini P.E.K.K.A, q=0.94"). It has no idea what actually *happens* next --
the score is a guess written by me, not a consequence.

This module replaces the guess with a measurement. For each placement the
scripted bot is willing to consider, copy the simulator, play that card, let
both sides play on for HORIZON seconds, and look at the board. Then pick the
placement whose future looks best.

That is tree search with the depth dial at 1:

    now --+-- Giant @14,17        --> [both sides play on 8s] --> value
          +-- Mini P.E.K.K.A @3,21 --> [both sides play on 8s] --> value
          +-- hold                --> [both sides play on 8s] --> value

It branches once at the root and then each line is a single thread, because
the continuation is played by `scripted`, not searched. A full tree branches
again at every level, which is where the 6913-action explosion and all the
bandit machinery (Thompson sampling et al) come from. We dodge that by only
considering the 3-8 placements the scripted bot proposed -- three orders of
magnitude of pruning, for free, from code we already had.

What it therefore cannot see:
  * their *best* reply, only the reply the scripted bot would make;
  * our own follow-up ("Giant now, Musketeer behind it in 3s").
Depth is a dial, not a fork: depth 2 is the same code with 8x the rollouts.

No training. No GPU. No data. It runs today, which is the point -- it is the
honest answer to "how does it learn the consequences of its actions" while
perception and the real-game pipeline are still blocked on a phone.
"""

import copy
import time
from dataclasses import dataclass

import numpy as np

import scripted
from cards import BY_ID, COSTS, IS_SPELL
from sim import TICK, Sim, random_policy
from state import ARENA_H, MATCH_LENGTH, NOOP, decode_action

HORIZON = 8.0           # seconds of future to simulate per candidate
MAX_CANDIDATES = 8
# A spell must beat holding by at least this much. Live on 2026-12-10 it cast
# Arrows at gains of 0.000, 0.008 and 0.02 -- noise, and 3 elixir gone each
# time -- while the casts that paid off scored 0.19-0.29.
SPELL_MIN_GAIN = 0.05
# The rollout only sees HORIZON seconds, so a play that pays off later (a
# Giant from behind the king, support placed behind a tower) always loses to
# one that hits something now -- the root of the bridge spam. The rules'
# own score, which knows card roles, breaks near-ties in its favour.
RULE_PRIOR = 0.04      # widest the scripted bot ever proposes, measured
BUDGET_MS = 150.0       # anytime cap; CR's own deploy delay is ~1000ms
CROWN_WEIGHT = 2.0      # a tower *destroyed* is worth more than a tower at 1%
MATERIAL_WEIGHT = 0.35  # credit for units alive and advanced, see _material
OPP_NOISE = 0.0         # 0 = plan against scripted; >0 mixes in random replies


# --------------------------------------------------------------- evaluation

def _material(sim: Sim, team: int) -> float:
    """Units on the field, worth their elixir cost scaled by health and by how
    far they have advanced. Without this, an 8-second horizon is too short to
    ever justify spending: a Giant pays off at ~20s, so pure tower-HP scoring
    would make holding elixir forever look optimal."""
    m = 0.0
    for e in sim.entities:
        if e.is_tower or not e.alive:
            continue
        toward_enemy = (ARENA_H - 1 - e.y) if e.team == +1 else e.y
        progress = toward_enemy / (ARENA_H - 1)
        worth = COSTS[e.card_id] * e.hp_frac * (0.5 + progress)
        m += worth if e.team == team else -worth
    return m / 10.0


def value(sim: Sim, team: int) -> float:
    """How good the board is for `team`. Towers dominate; material breaks the
    ties that an 8-second window cannot resolve."""
    mine = sum(t.hp_frac for t in sim.towers(team))
    theirs = sum(t.hp_frac for t in sim.towers(-team))
    crowns_for = sum(1 for t in sim.towers(-team) if not t.alive)
    crowns_against = sum(1 for t in sim.towers(team) if not t.alive)
    return ((mine - theirs)
            + CROWN_WEIGHT * (crowns_for - crowns_against)
            + MATERIAL_WEIGHT * _material(sim, team))


# --------------------------------------------------------------- rollouts

def _continuation(noise: float, rng):
    """The policy both sides play once the forced first action is in. Pure
    scripted is deterministic, so one rollout per candidate is exact; with
    noise > 0 the opponent sometimes plays something random instead, which is
    what makes averaging over several rollouts mean anything."""
    if noise <= 0.0:
        return scripted.policy
    def pol(s, t):
        if rng.random() < noise:
            return random_policy(s, t, rng, p_play=1.0)
        return scripted.policy(s, t)
    return pol


def rollout(sim: Sim, team: int, action: int, horizon: float = HORIZON,
            noise: float = OPP_NOISE, rng=None) -> float:
    """Play `action` for `team`, then let the match run on. Returns the CHANGE
    in value, so playing a card is scored against the position we were already
    in rather than against the other candidates' positions."""
    s = copy.deepcopy(sim)
    base = value(s, team)
    cont = _continuation(noise, rng if rng is not None else np.random.default_rng(0))

    mine = action
    for _ in range(int(round(horizon / TICK))):
        if s.over:
            break
        theirs = cont(s, -team)
        s.step(mine, theirs) if team == +1 else s.step(theirs, mine)
        mine = cont(s, team)
    return value(s, team) - base


# --------------------------------------------------------------- planning

@dataclass
class Planned:
    action: int
    gain: float             # rollout value minus the value of holding
    rule_score: float       # what the scripted bot thought of it
    why: str
    rollouts: int
    ms: float
    considered: int

    @property
    def name(self) -> str:
        d = decode_action(self.action)
        return "hold" if d is None else f"{BY_ID[d[0]].name} @{d[1]},{d[2]}"


def plan(sim: Sim, team: int, horizon: float = HORIZON, n_rollouts: int = 1,
         budget_ms: float = BUDGET_MS, noise: float = OPP_NOISE,
         max_candidates: int = MAX_CANDIDATES, seed: int = 0):
    """-> Planned, or None when there is nothing to decide.

    Anytime: candidates are tried in the scripted bot's own preference order
    and the clock is checked between them, so a tight budget degrades to
    "the scripted bot's choice, verified" rather than to a timeout."""
    st = sim.state_for(team)
    cands = scripted.candidates(st)
    if not cands:
        return None                     # nothing affordable or worth playing
    cands.sort(key=lambda c: c.score, reverse=True)
    cands = cands[:max_candidates]

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    reps = max(1, n_rollouts) if noise > 0 else 1

    def score(action):
        return float(np.mean([rollout(sim, team, action, horizon, noise, rng)
                              for _ in range(reps)]))

    # Holding is a candidate too, and it is the baseline every play is judged
    # against: a placement must beat doing nothing, not merely beat the other
    # placements. It is evaluated first so the budget can never skip it.
    hold = score(NOOP)
    best, best_v, tried = None, hold, 1
    best_adj = hold

    for c in cands:
        if (time.perf_counter() - t0) * 1e3 > budget_ms:
            break
        v = score(c.action)
        tried += 1
        if IS_SPELL[c.card_id] and v - hold < SPELL_MIN_GAIN:
            continue
        adj = v + (0.0 if IS_SPELL[c.card_id] else RULE_PRIOR * c.score)
        if v > hold and adj > best_adj:    # still has to beat doing nothing
            best, best_v, best_adj = c, v, adj

    ms = (time.perf_counter() - t0) * 1e3
    if best is None:
        return Planned(NOOP, 0.0, 0.0, f"hold beat all {tried - 1} placements",
                       tried * reps, ms, len(cands))
    return Planned(best.action, best_v - hold, best.score, best.why,
                   tried * reps, ms, len(cands))


def policy(sim: Sim, team: int, explain: bool = False, **kw) -> int:
    p = plan(sim, team, **kw)
    if p is None:
        return NOOP
    if explain and p.action != NOOP:
        print(f"t={sim.t:5.1f} {p.name:22s} gain={p.gain:+.3f} "
              f"(rule {p.rule_score:.2f}) {p.considered} cands "
              f"{p.rollouts} rollouts {p.ms:5.1f}ms  {p.why}")
    return p.action


if __name__ == "__main__":
    print("one planned decision, mid-match\n")

    # Run a mirror match forward to the first tick where the rules actually
    # have a choice to make. Most ticks have none -- the bot is saving up.
    sim = Sim(seed=3)
    while not sim.over:
        if sim.t > 20.0 and len(scripted.candidates(sim.state_for(+1))) >= 3:
            break
        sim.step(scripted.policy(sim, +1), scripted.policy(sim, -1))

    st = sim.state_for(+1)
    cands = sorted(scripted.candidates(st), key=lambda c: c.score, reverse=True)
    print(f"t={sim.t:.1f}s  elixir {st.own_elixir:.1f}  "
          f"hand {[BY_ID[c].name for c in st.hand]}")
    print(f"{len(cands)} candidates proposed by the rules\n")

    t0 = time.perf_counter()
    rows = [("hold", None, rollout(sim, +1, NOOP))]
    for c in cands[:MAX_CANDIDATES]:
        rows.append((f"{BY_ID[c.card_id].name} @{c.x},{c.y}", c.score,
                     rollout(sim, +1, c.action)))
    ms = (time.perf_counter() - t0) * 1e3

    best = max(rows, key=lambda r: r[2])
    for name, rule, v in rows:
        rs = "  -- " if rule is None else f"{rule:.2f}"
        print(f"  {name:24s} rule {rs}  rollout {v:+.3f}"
              f"{'   <-- best' if (name, rule, v) == best else ''}")
    print(f"\n{ms:.0f}ms for {len(rows)} rollouts of {HORIZON}s each "
          f"({ms / len(rows):.0f}ms per rollout)")

    # The rules' favourite is not always the planner's.
    p = plan(sim, +1)
    print(f"\nrules say : {BY_ID[cands[0].card_id].name} @{cands[0].x},{cands[0].y}"
          f"  (score {cands[0].score:.2f})")
    print(f"planner   : {p.name}  gain over holding {p.gain:+.3f}")
    print(f"            {p.considered} candidates, {p.rollouts} rollouts, {p.ms:.0f}ms")
