r"""Run recorded matches through the current eyes, tracker and opponent model.

The slow part (the networks) is cached per session in data/looks/, so the
tracker and everything after it can be tried again in seconds.

    python replay.py sessions/20261211-005658            # summary per match
"""
import json
import pathlib
import pickle

import numpy as np

from account import DECK
from belief import PlayWatcher
from cards import BY_ID
from state import OpponentModel, elixir_rate
from tracker import Tracker

CACHE = pathlib.Path(__file__).parent / "data" / "looks"


def matches(session):
    """-> {n: {"readings": [...], "plays": [...], "end": event}}"""
    out, n = {}, None
    for line in open(pathlib.Path(session) / "log.jsonl"):
        e = json.loads(line)
        if e["kind"] == "match_start":
            n = e["n"]
            out[n] = {"readings": [], "plays": [], "end": None, "start": e}
        elif n is not None and e["kind"] == "reading" and e.get("frame"):
            out[n]["readings"].append(e)
        elif n is not None and e["kind"] in ("play", "blind_play"):
            out[n]["plays"].append(e)
        elif e["kind"] == "match_end" and n is not None:
            out[n]["end"], n = e, None
    return out


def looks(session, every=1, only=None, verbose=True):
    """{frame file: sightings}, computed once."""
    from PIL import Image
    session = pathlib.Path(session)
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{session.name}.pkl"
    have = pickle.load(open(p, "rb")) if p.exists() else {}
    want = [r["frame"] for n, m in matches(session).items() if only is None or n in only
            for r in m["readings"][::every]]
    todo = [f for f in dict.fromkeys(want) if f not in have]
    if todo:
        from eyes import Watcher
        w = Watcher()
        for i, f in enumerate(todo):
            have[f] = w.look(np.asarray(Image.open(session / f).convert("RGB")))
            if verbose and i % 500 == 499:
                print(f"  {i + 1}/{len(todo)} frames", flush=True)
        pickle.dump(have, open(p, "wb"))
    return have


def reread_towers(session, ms):
    """Logged tower health comes from whatever reader ran that day; read it
    again from the frames. 2026-12-11's log said 0.96 for a tower at 0.23."""
    from PIL import Image

    import perceive
    session = pathlib.Path(session)
    p = CACHE / f"{session.name}.towers.json"
    have = json.loads(p.read_text()) if p.exists() else {}
    for m in ms.values():
        own, opp = perceive.TowerFilter(), perceive.TowerFilter()
        for r in m["readings"]:
            f = r["frame"]
            if f not in have:
                img = np.asarray(Image.open(session / f).convert("RGB"))
                have[f] = [perceive.read_tower_fracs(img, True), perceive.read_tower_fracs(img, False)]
            r["own_towers"], r["enemy_towers"] = own.update(have[f][0]), opp.update(have[f][1])
    CACHE.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(have))
    return ms


def play_back(match, seen, deck=DECK):
    """Yield (reading, units [(Unit, Track)], tracker, watcher, model) in order."""
    tr, pw, model, last, done = Tracker(deck), PlayWatcher(), OpponentModel(), 0.0, None
    for r in match["readings"]:
        if r["frame"] == done or r["frame"] not in seen:
            continue
        done, t = r["frame"], r["t"]
        model.tick(t - last, elixir_rate(t))
        last = t
        tr.update(seen[r["frame"]], t)
        units = tr.units(t)
        pw.update(units, t, model, our_side_open=min(r["own_towers"][:2]) <= 0)
        yield r, units, tr, pw, model


if __name__ == "__main__":
    import sys
    s = sys.argv[1]
    seen = looks(s)
    for n, m in matches(s).items():
        for r, units, tr, pw, model in play_back(m, seen):
            pass
        print(f"match {n}: {len(pw.plays)} enemy plays, spent {sum(BY_ID[p['card']].cost for p in pw.plays)}; "
              + ", ".join(BY_ID[c].name for c in model.cards_seen))
