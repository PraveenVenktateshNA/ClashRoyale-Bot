# clash-royale-bot

Goal: a bot that crosses Arena 1 (400 trophies). Scope frozen at the 12
cards a fresh account owns, at their starting levels.
Full plan in [ROADMAP.md](ROADMAP.md).

## Status

| Piece | File | State |
|---|---|---|
| Arena 1 card table (12 cards, level-aware) | `cards.py` | done, stats need calibration |
| State / tensor / legality mask | `state.py` | done, 22 tests passing |
| Headless simulator | `sim.py` | done, 25 tests passing, 1400x realtime |
| Scripted bot | `scripted.py` | done, 100% vs random (200-0) |
| Rollout planner | `plan.py` | done, 100% vs scripted (30-0), 88ms/decision |
| Policy evaluation harness | `evaluate.py` | done, Wilson CIs |
| Replay viewer | `replay.py` | done, local HTML, no server |
| RL training | `train.py` | **next — PPO in-sim vs the planner** |
| Device plumbing (adb taps) | `capture.py` | written, 23 tests; needs a phone to calibrate |
| Perception (frame → State) | `perceive.py` | not started |
| Learning | — | not started, months away |

## Setup

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q      # 104 passed
.venv/bin/python state.py          # prints tensor + action-space sizes
.venv/bin/python sim.py            # plays 20 random-vs-random matches
.venv/bin/python evaluate.py       # win rates with confidence intervals
.venv/bin/python plan.py           # one planned decision, candidate by candidate
.venv/bin/python replay.py         # writes replay.html, then: open replay.html
```

## The state layer

Everything talks through `State`. The simulator and the real game both
produce one, so a policy trained in-sim deploys unchanged.

- **spatial** `(13, 32, 18)` — one channel per card holding signed HP fraction
  (+ ally, − enemy), plus a tower channel.
- **vector** `(95,)` — elixir, hand, next card, timer, elixir rate, six tower
  HPs, the *computed* opponent model (their elixir, cards seen, predicted next
  four, what they can afford), and card levels on both sides.
- **actions** `6913` = 12 cards × 576 tiles + no-op, as `(card_identity, tile)`
  — not `(hand_slot, tile)`, since slots shuffle but identities don't.
- **`action_mask()`** encodes the rulebook: affordability, hand membership,
  troops in own half only, nothing in the river, spells anywhere. The policy
  never spends a gradient step learning that it can't afford a Giant.

Rules live in code. Strategy is learned or scripted on top.

## Cards and levels

The roster is exactly what a new account has: the 8 **Training Camp** cards
(Knight, Archers, Arrows, Giant, Musketeer, Mini P.E.K.K.A, Fireball, Minions)
plus the 4 **Goblin Stadium** unlocks (Spear Goblins, Goblins, Goblin Hut,
Goblin Cage). The Training Camp 8 are a legal deck on their own, so that is
the default deck.

Levels are shared across rarities but each rarity *starts* at a different
number, so equal-level cards are equally strong:

| rarity | starts at |
|---|---|
| common | 1 |
| rare | 3 |
| epic | 6 |
| legendary | 9 |
| champion | 11 |

A fresh account therefore holds commons at level 1 and rares at level 3 —
**not everything at 1**. Stats in `cards.py` are each card's value *at its own
starting level*, and `scale()` applies +10% compounding from there:
`base × 1.1^(level − start_level)`. Scaling a rare from level 1 instead would
inflate it by 1.1³ = 33%.

Absolute HP is health-bar fraction × max HP *at that unit's level*, so the
level matters as much as the card identity. `Unit.level` comes from the level
badge next to the health bar; `OpponentModel.levels` records theirs as each
card is first seen, defaulting to that card's starting level when unseen.

The network is fed **upgrade steps above start**, not raw level numbers —
otherwise a level-3 rare would read as an advantage over a level-1 common when
in fact they are even. `initial_state(upgrades=n)` adds n levels to every
card, which models an upgraded account honestly.

## The simulator

`sim.py` runs a match headlessly at **~1400x realtime** (~470 matches/min on
one core), which is what makes RL arithmetically possible at all: 100k matches
is about 3.5 hours, versus 208 days of real play.

It models what decides Arena 1 matches — elixir, the 8-card cycle, the ~1s
deploy delay, two-bridge lane pathing, target selection (air/ground, and
Giant's buildings-only aggro), hit-speed combat, splash spells at reduced
damage to towers, crowns, the clock. It does *not* model charge mechanics,
death damage, spawner output, knockback or overtime.

`sim.state_for(team)` returns the same `State` the perception layer will
produce from a screenshot, so a policy cannot tell which one it is looking at.
Both sides see themselves at the bottom, so the action space is identical for
whoever is acting.

**Fidelity is not assumed.** The constants come from `cards.py`, where they are
marked CALIBRATE, and Phase 2.5 fits them against recorded matches. Until then
this is a sparring partner for the scripted bot, not ground truth.

## The scripted bot

`scripted.py` is Track A: no learning. Every affordable card proposes a few
candidate placements, each is scored, and the best is played if it clears a
threshold — so the bot can explain itself (`act(st, explain=True)` prints its
reasoning) and adding a rule is a local change rather than another branch in
an if/else chain.

What it knows: biggest-threat selection, counter quality (anti-air matching,
high-DPS answers to tanks, buildings to distract a Giant, splash against
swarms), placement depth by range, elixir reserve, spell value thresholds,
and pushing the already-damaged lane.

Measured (`evaluate.py`, 95% Wilson intervals, sides swapped every match):

| matchup | win rate | crowns |
|---|---|---|
| scripted vs do-nothing | 100% [96.3, 100] | 300–0 |
| scripted vs random | 100% [98.1, 100] | 262–0 |
| scripted vs scripted | 50% [40.4, 59.6] | 0–0 |

The mirror match is the interesting row: **two scripted bots never destroy a
tower**, so mirrors end 0–0 on the HP tiebreak. Defence dominates offence in
the current sim. That is a fidelity question as much as a bot question, and
the sim constants are still uncalibrated, so it is not worth tuning against
yet — it gets revisited after Phase 2.5. The planner below breaks it.

## The rollout planner

`plan.py` keeps the scripted bot's rules but throws away its *scores*. A rule
score is a guess I wrote; a rollout is a measurement. For each placement the
rules propose, copy the simulator, play that card, let both sides play on for
8 seconds, and compare the board to what holding would have given.

```
now --+-- Giant @3,17          --> [both sides play on 8s] --> +0.006
      +-- Musketeer @3,17      --> [both sides play on 8s] --> +0.119
      +-- Mini P.E.K.K.A @3,17 --> [both sides play on 8s] --> +0.169  <-- picks
      +-- hold                 --> [both sides play on 8s] --> +0.006
```

This is tree search with the depth dial at **1**: it branches once at the
root, then each line is a single thread played out by `scripted` rather than
searched. A full tree branches again at every level, which is where the
6913-action explosion and the bandit machinery (Thompson sampling and friends)
come from. We dodge all of it because the rules propose only **3–8**
placements — three orders of magnitude of pruning, from code we already had.

| | full tree | `plan.py` |
|---|---|---|
| branches at the root | 6913 | 3–8 |
| branches below it | 6913 per level | 1 (scripted plays it out) |
| lines evaluated | millions | 3–8 |
| needs Thompson sampling | yes | no, plain averaging |

Measured, same harness: **100% vs the scripted bot [88.6, 100], 30–0, crowns
30–0**. That crown column is the result. Two scripted bots never destroy a
tower; the planner destroys one per match, and it was never told how — it
found that pushes work by simulating them. The defence-dominant equilibrium
was a scoring artefact, not a sim artefact.

Cost: **~25 ms per rollout, ~88 ms per decision** (3 candidates + the hold
baseline), inside Clash Royale's own ~1000 ms deploy delay. `budget_ms`
caps it: candidates are tried in the rules' own preference order and the clock
is checked between them, so a tight budget degrades to "the scripted bot's
choice, verified" instead of to a timeout. Holding is evaluated first and
never skipped — a placement has to beat doing nothing, not just beat its
rivals.

What it cannot see: **their best reply** (only the reply `scripted` would
make) and **our own follow-up** ("Giant now, Musketeer behind it in 3 s").
Depth is a dial, not a fork — depth 2 is the same code with 8× the rollouts,
~770 ms, still inside the deploy delay. No training, no GPU, no data: this
runs today, while perception is still blocked on a phone.

## Watching a match

Win rates say *that* a policy works; a replay says *what it is doing*, which
is how you catch a bot that wins by accident or a unit walking through a wall.

```sh
.venv/bin/python replay.py                          # scripted vs scripted
.venv/bin/python replay.py --p1 planner --p2 scripted   # watch the planner win
.venv/bin/python replay.py --p1 scripted --p2 random --seed 7
.venv/bin/python replay.py --ascii                  # in the terminal instead
open replay.html
```

It writes a single self-contained HTML file — the match data is embedded, so
it opens straight off disk with no server and nothing uploaded. Play/pause,
scrub, 1-8x speed. Allies blue at the bottom, enemies red at the top, dashed
ring = air unit, square = building, HP bars above everything, live elixir and
hand for both sides.

The useful part is the **decision log**: every play the scripted bot makes is
recorded with its own reasoning string, so you can read why it did something:

```
 47.3s  Mini P.E.K.K.A  @3,21 - counter Giant (q=0.94, urg=0.41)
 52.1s  Arrows          @9,20 - spell value 2.3
 61.0s  Giant           @14,17 - push
```

The planner logs its own reasoning the same way, in rollout terms:

```
 58.8s  Mini P.E.K.K.A  @3,21 - gain +0.16 over holding, beat 2 rivals in 88ms
```

## Your side: Phase 0 (when you can)

Perception can't be written without frames, and frames need a device.

1. **Android device or emulator** with Clash Royale installed. A spare phone
   is easiest; BlueStacks/Genymotion on the Mac also works but is slower.
2. `brew install android-platform-tools scrcpy`
3. Enable Developer Options → USB debugging on the phone, plug it in, accept
   the RSA prompt, then check: `adb devices` should list it.
4. Sanity check that we can see and touch the game:
   ```sh
   adb exec-out screencap -p > /tmp/frame.png   # we can see
   adb shell input tap 500 1200                 # we can touch
   ```

`capture.py` is already written and waiting. The moment `adb devices` lists
your phone:

```sh
.venv/bin/python capture.py --bench          # how fast can we see?
.venv/bin/python capture.py --calibrate      # writes calibration.png
open calibration.png
```

The calibration image draws our 18×32 tile grid over a real screenshot. Check
two things by eye: the **blue lines should sit on the river**, and the
**magenta dot on your own king tower**. If they're off, the fractions in
`capture.py`'s `Layout` get nudged until they aren't — that's the entire
calibration step, and it only has to be done once per device.

Then aim-test a tap before trusting it with a real match:

```sh
.venv/bin/python capture.py --tap 9 20 --slot 0   # play hand slot 0 at (9,20)
```

**Use a throwaway account** — automation is against Supercell's ToS.

### Why a card is two taps

Clash Royale needs the card selected first, then the tile. So an action
`(card_id, tile)` becomes *tap the hand slot holding that card*, then *tap the
tile*. The slot is looked up in the **observed** hand, which is exactly why
actions carry a card identity and not a slot index: slots shuffle as cards
cycle, identities don't.
