# clash-royale-bot

Goal: a bot that crosses Arena 1 (400 trophies). Scope frozen at 14 cards.
Full plan in [ROADMAP.md](ROADMAP.md).

## Status

| Piece | File | State |
|---|---|---|
| Arena 1 card table | `cards.py` | done, HP values need calibration |
| State / tensor / legality mask | `state.py` | done, 12 tests passing |
| Device plumbing (adb taps) | `capture.py` | **next — blocked on an Android device** |
| Perception (frame → State) | `perceive.py` | not started |
| Scripted bot | `scripted.py` | not started |
| Simulator | `sim.py` | not started |
| Learning | — | not started, months away |

## Setup

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q      # 12 passed
.venv/bin/python state.py          # prints tensor + action-space sizes
```

## The state layer

Everything talks through `State`. The simulator and the real game both
produce one, so a policy trained in-sim deploys unchanged.

- **spatial** `(15, 32, 18)` — one channel per card holding signed HP fraction
  (+ ally, − enemy), plus a tower channel.
- **vector** `(80,)` — elixir, hand, next card, timer, elixir rate, six tower
  HPs, and the *computed* opponent model (their elixir, cards seen, predicted
  next four, what they can afford).
- **actions** `8065` = 14 cards × 576 tiles + no-op, as `(card_identity, tile)`
  — not `(hand_slot, tile)`, since slots shuffle but identities don't.
- **`action_mask()`** encodes the rulebook: affordability, hand membership,
  troops in own half only, nothing in the river, spells anywhere. The policy
  never spends a gradient step learning that it can't afford a Giant.

Rules live in code. Strategy is learned or scripted on top.

## Your side: Phase 0 (do this next)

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

Once `adb devices` shows your phone, `capture.py` and the perception work can
start. **Use a throwaway account** — automation is against Supercell's ToS.
