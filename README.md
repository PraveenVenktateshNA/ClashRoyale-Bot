# clash-royale-bot

Goal: a bot that crosses Arena 1 (400 trophies). Scope frozen at the 12
cards a fresh account owns, at their starting levels.
Full plan in [ROADMAP.md](ROADMAP.md).

## Status

| Piece | File | State |
|---|---|---|
| Arena 1 card table (12 cards, level-aware) | `cards.py` | done, stats need calibration |
| Our real deck and card levels | `account.py` | done, king level unconfirmed |
| State / tensor / legality mask | `state.py` | done, 22 tests passing |
| Headless simulator | `sim.py` | done, 25 tests passing, 1400x realtime |
| Scripted bot | `scripted.py` | done, 100% vs random (200-0) |
| Rollout planner | `plan.py` | done, 100% vs scripted (30-0), 88ms/decision |
| Policy evaluation harness | `evaluate.py` | done, Wilson CIs |
| Replay viewer | `replay.py` | done, local HTML, no server |
| RL training | `train.py` | **next — PPO in-sim vs the planner** |
| Device plumbing (adb taps) | `capture.py` | written, 23 tests; needs a phone to calibrate |
| Perception (frame → State) | `perceive.py` | elixir + towers + hand done |
| Unit detection | `detect.py` | pretrained YOLOv8; towers excellent, units ~50% recall |
| Streaming capture (scrcpy) | `stream.py` | done, 59.5 fps, ~222ms end to end |
| Learning | — | not started, months away |

## Setup

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q      # 157 passed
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
| scripted vs random | 100% [98.1, 100] | 600–0 |
| scripted vs scripted | 49.8% [42.9, 56.6] | 6–9 |

The mirror is near-dead-even with 47 draws in 200, which is what a mirror
should look like.

## One seed, one match

These numbers are the *second* set. The first set was wrong, and the way it
was wrong is worth keeping written down.

`Sim(seed=...)` seeded `self.rng`, and `self.rng` was used by nothing except
`random_policy`. The deck was never shuffled. So two **deterministic**
policies replayed the identical 180 seconds for every seed, and 200 "matches"
were one match reported 200 times:

```
seed 0: result (1, 0, 0)  margin +0.220714
seed 1: result (1, 0, 0)  margin +0.220714      <- every seed, forever
```

The win rates were directionally right but the confidence intervals were
fiction — `n` was effectively 1. It showed up as an absurdity: upgrading one
card to level 2 gave a **0%** win rate [0.0, 6.0], because one arbitrary
reshuffle of the bot's candidate ordering was being replayed 60 times rather
than averaged over 60 matches. Only the `vs random` rows were ever valid,
because `random_policy` consumes the rng and so those matches genuinely
differed.

The fix is the thing real Clash Royale does and we did not: **shuffle the
8-card cycle at match start**. One line, and now a seed buys a match.
`Sim(shuffle=False)` pins the order back for tests that need a known hand.
`test_seeds_produce_different_matches` is the regression test that would have
caught it on day one.

The lesson is not about shuffling. It is that **an evaluation harness can
report a tight confidence interval over a sample size of one**, and nothing
in the output looks wrong. Draws and crown totals were the tell: exactly
0–0 crowns and exactly 50.0% should have been read as suspicious long before
they were.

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

Measured over 100 shuffled matches, sides swapped:

| matchup | win rate | crowns |
|---|---|---|
| planner vs scripted, equal levels | 98.5% [93.8, 99.7] | 66–2 |
| planner (our levels) vs scripted (fresh) | 100% [96.3, 100] | 117–0 |

The crown column is the result. Two scripted bots take 0.03 crowns a match
between them; the planner takes **0.66**, and it was never told how — it found
that pushes work by simulating them. The defence-dominant equilibrium was a
scoring artefact in my hand-written numbers, not a property of the simulator.

It also loses one match in a hundred, which is healthier than a perfect
record: it means the harness is now measuring something with variance in it.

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

## Our account

`account.py` records what this account actually holds, because
**levels are not comparable across rarities** — a level-3 common has had two
upgrades, a level-3 rare has had none. What matters is upgrade steps above
each card's own starting level.

Goblin Stadium (Arena 1), 0 trophies, recorded 2026-11-03:

| card | rarity | level | starts at | steps | HP vs fresh |
|---|---|---|---|---|---|
| Knight | common | 2 | 1 | +1 | +10% |
| Archers | common | 3 | 1 | +2 | +21% |
| Mini P.E.K.K.A | rare | 4 | 3 | +1 | +10% |
| Minions, Arrows | common | 1 | 1 | — | base |
| Fireball, Giant, Musketeer | rare | 3 | 3 | — | base |

Four upgrade steps across eight cards. Measured against a fresh opponent,
same bot both sides:

| level edge | win rate | crowns |
|---|---|---|
| Archers +1 only | 61.8% [54.9, 68.2] | 8–3 |
| every card +1 | 86.0% [80.5, 90.1] | 45–1 |
| **our account** | **88.2% [83.1, 92.0]** | **67–0** |

Those four steps are worth roughly as much as a uniform +1 across all eight,
because they are concentrated in Archers — the card the bot defends with most.
Treat the magnitude as provisional: it is measured in a simulator whose
constants are still `CALIBRATE`.

King Tower level is still **unconfirmed** in `account.py` and scales all three
towers, so it is worth reading off the game.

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

### Capture latency is the real-time budget

Measured on a OnePlus 11 (1080×2412, Android):

| path | latency |
|---|---|
| raw `screencap` | **1021 ms** [922, 1102] |
| PNG `screencap -p` | 1699 ms [1629, 1777] |

Where it goes: ~190 ms is `screencap` on the phone, **~900 ms is shipping a
10.4 MB raw RGBA frame over USB 2.0** at ~11 MB/s. The OnePlus 11's port is
USB 2.0, so a better cable changes nothing, and compressing on device is a
wash — `screencap | gzip -1` reaches 4.5 MB but spends the saved transfer
time on CPU (~1.0 s total, measured).

This is fine for **calibration** and for **recording training data**, which
need single frames. It is not fine for **live play**, which needs the whole
see–think–tap loop inside Clash Royale's ~1000 ms deploy delay — capture
alone would eat all of it.

**Fixed** by `stream.py`, which stops shipping raw frames.

`adb screenrecord` was the obvious route and it does not work on this phone:
on a OnePlus 11 running Android 16 it never emits a byte and then cannot be
killed — the process survives SIGKILL, a device-side `timeout` and its own
`--time-limit`, and only a reboot clears it. That happened at a bad size and
again at native size, screen awake and the game in the foreground, so it is
the binary rather than the arguments. The precise cause was never
established; that the path is unusable here was.

scrcpy captures through SurfaceControl and MediaCodec instead, and works. We
run `scrcpy --no-window` recording Matroska into a named pipe that ffmpeg
decodes — mkv because it survives a pipe, where mp4 would need to seek back
and patch its header.

Measured on the same phone:

| | `screencap` | scrcpy stream |
|---|---|---|
| per frame | 1021 ms | **17 ms** (59.5 fps) |
| staleness when read | — | 19 ms mean, 42 ms p90 |
| glass-to-RAM (tap → visible) | — | **222 ms** mean (155–300) |

The last row is the honest one: frame age starts at our decode and ignores
capture, encode and the USB hop, while glass-to-RAM is a controlled tap timed
until the change appears in a decoded frame. It includes the phone's own UI
redraw, so it is an upper bound.

Startup costs 11 s once, pushing the scrcpy server — irrelevant per match,
and a reason to hold the stream open rather than reopen it.

### The latency budget, finally closed

| stage | cost |
|---|---|
| stream a frame | ≤222 ms (was 1021 ms) |
| `perceive()` | **0.1 ms** |
| `plan()` | ~90 ms |
| `adb input tap` | **~110 ms** (measured; not free) |
| **total** | **~420 ms** |

Inside Clash Royale's own ~1000 ms deploy delay, so **live play is
arithmetically possible**. It was not before: capture alone exceeded the
whole budget. Note that the tap costs more than the planner does — if
anything ever needs optimising next, it is the output side, not the thinking.

### Verified on real hardware

Deploying hand slot 0 at tile (9, 20) in a live match put the unit at
**(9.13, 20.10)** — 0.13 × 0.10 tiles of error, confirmed by image
differencing and by eye. The grid was fitted on one arena's artwork and
verified in a different one, so it is skin independent.

That closes the **output** half of the loop: a policy's integer action
becomes a card on the intended tile. What is still missing is the **input**
half — nothing yet turns a frame into a `State`, so the planner has no
eyes. That is `perceive.py`.

## Perception

`perceive.py` turns a frame into a `State`. Built in order of what can be
read **without training data**:

| reading | method | data needed | state |
|---|---|---|---|
| elixir | bar fill | none | ✅ |
| tower HP ×6 | bar fill × known max | none | ✅ |
| match clock | counted locally | none | ✅ |
| your hand | colour-signature match | 12 crops | ✅ bootstrap |
| **units on field** | **object detection** | **labels** | ❌ |

Validated against `fixtures/match_1080x2412.png`, a real mid-match frame
whose true values are printed on the screen itself:

| tower | read | printed |
|---|---|---|
| our left | DESTROYED | destroyed |
| our right | 529 | 548 |
| our king | 1834 | 1851 |
| enemy left / right | 1390 | 1400 |
| elixir | 10.0 | 10 |

Within 1.4%. Two things that cost time and are worth not re-learning:

**Bars are found by fixed rectangle, not by search.** Searching for them by
colour failed twice — it latched onto the blue roofs of our own towers, then
onto the gold crown emblems stamped on them. Towers don't move, so their bars
don't either.

**An undamaged King Tower draws no HP bar.** Reading "no bar" as destroyed is
right for a princess tower and exactly wrong for a king — it would tell the
bot it had already won. A king with no bar is full; a king that is actually
destroyed ends the match.

### Units: a pretrained detector, not one we trained

We did not train this. [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector)
is a YOLOv8 built from ~19k hand-verified tracks off YouTube plus 30k
synthetic arena frames, 174 classes, 0.839 mAP50 on phone frames. **All 12 of
our cards are in it**, so the expensive part of this project — recording and
labelling matches — was already done by someone else. Weights are 6.6 MB and
gitignored; `detect.py` prints the download command if they are missing.

Checked on a real frame of ours, not taken on trust:

| | result |
|---|---|
| towers | ✅ all found, 0.86–0.97 |
| deploy indicator (`clock`) | ✅ found — it marks a landing card |
| units | ⚠️ **about half** found |
| classes | ⚠️ unreliable — called an Arena 1 unit `electro-giant` |

Detection is also **visibly sensitive to the arena crop**, because the model
was trained on 568×896 crops from 16:9 footage and this phone is 20:9. The
crop is a calibrated constant, not an assumption.

**A fix that backfired, kept here as a warning.** Since an Arena 1 opponent
can only own the same 12 cards we do, restricting the class set should turn
`electro-giant` into the right answer for free. It does not: filtering
*deletes* the detection instead of correcting it, so the unit we had just
deployed went from wrongly-named to entirely invisible. A wrong label is
recoverable; a blind spot is not. `detect.last_dropped` now records what was
thrown away rather than hiding it.

The proper fix is the second stage the same author ships: a DINOv2 crop
classifier that names a unit from its box (82.8% out-of-sample, 96.1% above
0.7 confidence). Detector finds boxes, classifier names them — and *that*
classifier can be restricted to our 12 safely, because it picks the best
allowed class instead of discarding the box.

Also approximate: **team is inferred from which half of the arena a unit
stands in**, since the detector reports no side. That is wrong for anything
that has crossed the river. The real signal is the HP-bar colour above each
unit, blue for ours and red for theirs.

### Why YOLO at all

The remaining piece is many small sprites that overlap, animate, rotate and
get tinted by spells, each needing a class, a position and a health fraction.
Template matching cannot do that; a detector can.

The reason to use YOLO is accuracy, **not** speed — speed was never the
constraint:

| stage | cost |
|---|---|
| capture (`screencap`) | **1021 ms** |
| planner | 90 ms |
| YOLOv8n on M1 | 30–60 ms |

Detection is ~20× cheaper than the capture it feeds on. YOLO's real cost is
**labels**, and the cheap way to get them is that the bot knows what it
deployed, where and when — so its own units label themselves. Only the
opponent's need hand-correction.

### Why a card is two taps

Clash Royale needs the card selected first, then the tile. So an action
`(card_id, tile)` becomes *tap the hand slot holding that card*, then *tap the
tile*. The slot is looked up in the **observed** hand, which is exactly why
actions carry a card identity and not a slot index: slots shuffle as cards
cycle, identities don't.
