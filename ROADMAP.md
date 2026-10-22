# Clash Royale Bot — Roadmap

Machine: Apple M1, 16 GB. Assumed effort: ~12 hrs/week.

---

## The reframe

Crossing Arena 1 means reaching **400 trophies**, against people who installed the
game last week. That bar does not require reinforcement learning. A few hundred
lines of hand-written rules, fed by a working vision pipeline, will very likely
clear it.

So separate the goal from the ambition:

| Track | What it is | Time | Confidence |
|---|---|---|---|
| **A — Engineering** | Scripted bot crosses Arena 1. Perception + counter table + elixir thresholds. No learning anywhere. | 5–7 weeks | Mostly known unknowns |
| **B — Research** | Self-play RL agent learns the game. Demonstrations, simulator, curriculum, PPO, sim-to-real. | 5–8 months on top of A | Real chance of a null result |

Track A is not a detour. It builds every piece Track B needs — capture, tap control,
perception, the state format — and hands you the one thing an RL project usually
lacks: **a baseline that is genuinely hard to beat.**

---

## Phases

Numbered because the order is load-bearing: each phase produces the input the next
one consumes. Phases 3 and 4 can overlap with the tail of Track A.

### Phase 0 — Plumbing (Week 1, Track A)

See the screen, touch the screen.

Android is the practical route: a real device over `scrcpy`, or an emulator, with
`adb shell input tap` for control. iOS mirroring gives you pixels but no way to
inject taps. Capture at 15 fps and measure end-to-end latency now — above ~300 ms
and you'll be fighting it for the rest of the project.

- **Deliverable** — a script that screenshots a live match and taps a named tile.
- **Checkpoint** — it plays one random card in a real game without crashing.

### Phase 1 — Perception (Weeks 2–4, Track A)

Pixels to state tensor.

Don't start from zero. https://github.com/Pbatch/ClashRoyaleBuildABot already ships
YOLOv8 unit detection, image-hash card recognition, and pixel-based elixir reading.
Fork it and add what it lacks for your purposes:

- HP fraction from health-bar fill
- ByteTrack for identity across frames
- Homography from screen space to arena tiles
- Inferred opponent elixir and deck cycle

- **Deliverable** — live overlay at 15 fps: boxes, team, HP%, tile coords, elixir, hand.
- **Checkpoint** — watch a full match with the overlay on. If what it prints matches
  what you see, the state tensor is real.

### Phase 2 — Scripted baseline (Weeks 4–6, Track A)

The thing that actually crosses Arena 1.

One fixed Arena 1 deck. A counter lookup table. Elixir thresholds, a bridge-push
rule, a spell rule for clustered swarms. Roughly 400 lines. Unglamorous, and it will
beat almost everything below 400 trophies because beginners misplay constantly.

- **Deliverable** — a rules engine reading the Phase 1 state tensor.
- **Checkpoint** — 400 trophies on a throwaway account. **Track A is done.**

### Phase 2.5 — Demonstrations (Weeks 5–7, bridges A and B)

Behavioural cloning from recorded matches. Precedent: OpenAI's VPT (Minecraft,
70k hours of video) and AlphaStar (971k human StarCraft replays used for supervised
init before any RL).

Clash Royale makes action extraction easy — unlike Minecraft, the action is nearly
directly observable: a unit appears at a tile, the hand slot changes, elixir drops by
the card's cost. Your Phase 1 CNN reads all three. Backdate each action by CR's ~1s
deploy delay.

**Record your own games rather than scraping YouTube.** Arena 1 footage barely exists,
and what does is edited, overlaid, and at wrong resolutions. Playing ~200 matches
yourself is ~10 hours, and instrumenting the Phase 0 tap layer gives you *perfectly
labelled* actions with no inference at all — plus it's exactly on-distribution for
your device and deck.

Two payoffs, the second more important than the first:

1. **Warm-start the RL.** Self-play from random weights burns its first ~10k games
   learning not to dump elixir. Starting from a BC policy skips that. Biggest single
   lever on the Phase 4 timeline.
2. **Calibrate the simulator.** The recordings give real (state, action, next_state)
   triples. Feed state+action into the sim, compare predicted next_state to reality,
   and *fit* the sim's parameters — troop speeds, hitpoints, damage, aggro radii — by
   minimising that error. This is system identification, and it directly attacks the
   project's #1 risk. It replaces the eyeball fidelity test in Phase 3 with a number.

Limits: BC cannot exceed its demonstrator (your own play is the ceiling); it suffers
compounding error once it leaves the demonstrated distribution; and ~200 games is only
~6,000 training pairs — enough to stop being random, nowhere near enough to be good.
The RL phase is what fixes all three.

- **Deliverable** — a labelled `(state, action)` dataset, a BC policy, and fitted sim
  parameters with a reported prediction error.
- **Checkpoint** — the BC policy plays recognisable Clash Royale (not good, but not
  random), and the calibrated sim predicts real match dynamics within a stated
  tolerance.

### Phase 3 — Simulator (Weeks 5–12, Track B)

A fake Clash Royale with no graphics.

Headless Python, emitting the *same state tensor* Phase 1 produces. Start at Stage 0
(one lane, four cards) and add one mechanic axis at a time: second lane, air units,
buildings, swarms. Target >5,000 matches/minute — a full 3-minute game costs ~12 ms.

- **Deliverable** — curriculum stages 0–5, fixed tensor shapes throughout so weights
  transfer between stages.
- **Checkpoint** — quantitative, using Phase 2.5 data: the sim's predicted
  next_state must track real recorded matches within a stated tolerance. Secondary
  sanity check: drop the Phase 2 scripted bot in and confirm it behaves as it does in
  the real game. **This is the test everyone skips.**

### Phase 4 — Learning (Months 3–6, Track B)

PPO self-play through the curriculum.

Conv encoder over the arena grid, masked policy head over (card × tile), value head.
Initialise from the Phase 2.5 BC policy, not from random. Walk up the curriculum,
carrying weights forward. This is also where the connectome
side-experiment belongs: at Stage 0 an episode costs milliseconds, so you can run
connectome-mask vs. random-sparse vs. dense at matched parameter count and get a real
answer in a day instead of guessing.

- **Deliverable** — a policy that clears every curriculum stage, plus the architecture
  comparison plot.
- **Checkpoint** — it beats the scripted bot inside the simulator by a clear margin.

### Phase 5 — Sim-to-real (Months 6–9, Track B)

Swap the state producer.

Randomise the sim's parameters during training — troop speeds, hitpoints, attack
timings, ±20% — so the policy learns strategy rather than memorising your wrong
physics. Then replace the sim's state emitter with the Phase 1 CNN and play for real.
Nothing about the policy changes; it never knew which side it was talking to.

- **Deliverable** — the trained agent on real ladder, win rate logged against the
  scripted baseline.
- **Checkpoint** — it holds above 400 trophies unaided. Highest-risk phase.

---

## Realistic timeline

| Milestone | When | Confidence |
|---|---|---|
| Bot taps cards in a live match | Week 1 | 95% |
| Full game state read from the screen | Week 4 | 85% |
| Scripted bot crosses Arena 1 — 400 trophies | Week 7 | 75% |
| 200 self-recorded matches, labelled | Week 7 | 90% |
| BC policy plays recognisable CR | Week 9 | 80% |
| Sim parameters fitted to recorded dynamics | Month 3 | 70% |
| Simulator passes the scripted-bot fidelity check | Month 3 | 65% |
| Self-play agent beats the scripted bot in-sim | Month 4 | 65% |
| RL agent crosses Arena 1 on real ladder | Month 7 | 50% |
| RL agent beats the scripted bot on real ladder | Month 8 | 40% |

Note the shape of that list: getting the RL agent to 400 trophies is not the hard
part. Beating your own scripted bot is — because at this trophy range hand-written
rules are genuinely strong, and a learned policy has to out-play them rather than
merely out-play beginners.

---

## What actually kills projects like this

**The simulator doesn't match the game.** Your troop speeds, aggro radii, and attack
timings will be wrong. A policy trained on wrong physics learns to exploit them, then
falls apart on contact with the real client. This is the single most common failure
mode in sim-to-real.
→ *Mitigation:* fit the sim to recorded real matches in Phase 2.5 (system
identification), then domain-randomise around the fitted values from day one of
Phase 4. Do not skip the Phase 3 fidelity checkpoint.

**Label grinding burns you out.** Hand-annotating thousands of frames is the least
interesting work in the project and the easiest place to quit.
→ *Mitigation:* start from the existing repo's trained detector, then generate
synthetic frames by compositing sprites from your own simulator. Perfect labels,
unlimited volume, zero tedium. Hand-label only a few hundred real frames to close the
gap.

**Scope creep in the simulator.** Every mechanic you add costs about a week and
multiplies the sample complexity of everything downstream. Card evolutions, tower
troops, and champions are all traps.
→ *Mitigation:* freeze the card pool at Arena 1's ~14 cards and do not reopen it
until Phase 5 is finished.

**Account bans.** Automating play violates Supercell's terms of service. Not a reason
not to build it, but a reason to expect the account to disappear at some point.
→ *Mitigation:* throwaway account from the start, nothing spent on it, short
evaluation runs rather than days of ladder grinding.

---

## Start here, this week

1. Get `scrcpy` + `adb` talking to an Android device or emulator, and confirm you can
   screenshot and tap from Python. Log the round-trip latency.
2. Clone ClashRoyaleBuildABot and run its state generator on a recorded match. You're
   deciding whether to build on it or borrow from it — either answer is fine, but
   decide before writing your own detector.
3. **Write the state tensor spec as actual code** — a `State` dataclass and a
   `to_tensor()` method. Both the CNN and the simulator have to agree on it, and
   changing it later means rewriting both.

Item 3 is the keystone. Everything else plugs into it.
