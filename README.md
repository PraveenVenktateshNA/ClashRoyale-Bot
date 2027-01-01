# ClashRoyale-Bot

A bot that plays real Clash Royale matches on an Android phone. It watches the
screen over USB, works out what is on the board, tries its options in a battle
engine, and taps the best one. Every match is logged so later versions can
learn from it.

It runs on a Mac (built on an M1, 16 GB) and plays on the phone through `adb`
and `scrcpy`. No emulator, no game files, no access to game servers: it only
sees the screen and taps, like a person.

> Automating play is against Supercell's Terms of Service. Use a throwaway
> account.

## How it plays

About every 0.4 s:

```
phone screen ──► EYES ──► MEMORY ──► BRAIN ──► HANDS ──► taps on the phone
                                                  │
                           every frame, option and result ──► LOG
```

1. **Eyes** (`perceive.py`, `eyes.py`, `badges.py`)
   - Elixir, tower health and our hand are read from fixed spots on the screen.
   - Units are found by two YOLO detectors, and named by a DINOv2 crop
     classifier that covers about 170 unit types.
   - The level badge over each unit gives its side, level and health.
2. **Memory** (`tracker.py`, `belief.py`)
   - Follows each unit from frame to frame.
   - Works out which cards the opponent has played, their likely deck, and
     roughly how much elixir they have.
   - Remembers our own hand while cards are greyed out.
3. **Brain** (`brain.py`)
   - Builds a list of ideas: answers to threats, Giant pushes with support
     behind them, spells that make a fair elixir trade, and a spread of
     placements for every card in hand.
   - Plays each idea 10 s forward in a C++ battle engine, against 3 guesses of
     the opponent's hand, with both sides playing on.
   - Scores the end position: towers and crowns first, then units left and
     elixir. It plays only if that clearly beats waiting, and never sits on
     full elixir.
   - About 150 ms per decision.
4. **Hands** (`capture.py`, `live.py`): select the card, tap the tile. Between
   matches it presses Play Again.
5. **Log** (`live.py`): frames, readings, every option with its score, whether
   the card landed, and the final crowns, in `sessions/<date>/log.jsonl`.

`viewer.py` opens a second screen on the Mac that shows what the bot sees and
thinks during a match: boxed units with name, level and health, towers,
elixir, hand, the opponent's likely deck, and the top options it weighed.

## Where it stands

| Part | State |
|---|---|
| Reading elixir, towers, hand | Working, including raised tower bars and towers on a sliver of health |
| Finding and naming units | 94% named correctly on sand-arena test frames, 87% on grass; tested on about 15 cards so far |
| Opponent tracking | Cards played, likely deck, elixir estimate. Enemy spells are not seen yet |
| Brain | Beat the previous rule-based bot 60 of 60 in simulation; Giant-push rules won 76% against the search alone |
| Win-predicting network (`judge.py`) | Trained on 1M simulated positions; did not beat the hand-written score, so it is off |
| Learning from its own matches | Not built yet; the logs it needs are being collected |

Real matches so far win some and lose some. It still plays weakly, and
strategy is the main thing left.

## What's next

1. Train a network to copy human play from a public dataset of about 1.9M
   positions from real matches.
2. Sharpen it by self-play in the battle engine, keeping a new version only if
   it beats the old one.
3. Learn from its own real matches: find the moments it lost a tower or wasted
   elixir, search those positions more deeply, and train on the answers.

## Setup

You need a Mac, an Android phone with USB debugging on, and a cable.

```sh
brew install android-platform-tools scrcpy ffmpeg
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./setup_engine.sh                  # fetches, patches and builds the battle engine
.venv/bin/python -m pytest -q      # 241 tests, no phone needed
```

**Models.** Not stored in the repo.
- The base unit detector and crop classifier come from
  [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector).
  `detect.py` prints the download command if a file is missing.
- Fine-tuned weights go in `models/`. Rebuild them with `train_own.py` and
  `tools/train_crop_head.py` from your own recordings.

**Your account.** Set your deck and card levels in `account.py`. The brain
plans with those levels.

## Running it

Plug the phone in, unlock it, open Clash Royale on the Battle screen, then:

```sh
.venv/bin/python viewer.py &                # optional second screen
.venv/bin/python live.py --matches 5        # play 5 matches, then stop
.venv/bin/python live.py --dry-run          # watch and decide, but never tap
```

## Other tools

| File | What it does |
|---|---|
| `replay.py` | Runs a recorded match through the current eyes and memory |
| `grade.py` | Lists the bot's mistakes in a recorded session |
| `tools/dress_rehearsal.py` | Plays a recording to `live.py` in real time, with taps going nowhere |
| `judge.py` | Makes engine self-play data and trains the win predictor |
| `label.py`, `tools/harvest_crops.py`, `tools/cluster_crops.py` | Label units from our own recordings |

## Credits

- Battle engine: [ClashRoyaleEnv](https://github.com/itzik123/ClashRoyaleAi)
  (MIT), patched by `engine_patch.diff` for card levels and tower spell damage.
- Unit detector and crop classifier:
  [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector).

The early history, with the reasoning behind many design choices, is in
[docs/devlog-2026-11.md](docs/devlog-2026-11.md). The original plan is in
[ROADMAP.md](ROADMAP.md).
