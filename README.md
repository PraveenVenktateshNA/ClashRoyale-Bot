# ClashRoyale-Bot

A bot that plays Clash Royale on a real Android phone. It watches the screen,
figures out what's happening, decides what to play, and taps it in.

Still a work in progress.

> Automating play is against Supercell's Terms of Service. Use a throwaway
> account.

## Setup

Needs a Mac, an Android phone with USB debugging on, and a cable.

```sh
brew install android-platform-tools scrcpy ffmpeg
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./setup_engine.sh
.venv/bin/python -m pytest -q
```

Model weights aren't included.

## Run

Phone plugged in, Clash Royale open on the Battle screen:

```sh
.venv/bin/python live.py --matches 5
```

## Credits

- Battle engine: [ClashRoyaleEnv](https://github.com/itzik123/ClashRoyaleAi) (MIT)
- Unit detector: [SudhishNeel/clash-royale-detector](https://huggingface.co/SudhishNeel/clash-royale-detector)
