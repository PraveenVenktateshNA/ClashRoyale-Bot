r"""Record matches into a labelled dataset for the unit detector.

The detector is the last missing piece, and what it needs is not compute --
a YOLOv8n runs in 30-60ms on an M1 against a 222ms frame -- but LABELS. A
pretrained detector knows people and cars; it has never seen a Mini P.E.K.K.A.

Drawing boxes by hand is the expensive part of any detection project, so this
module avoids most of it. While YOU play normally:

  * `perceive()` reads our hand every frame, for free (0.1ms). When a card
    LEAVES the hand we know exactly WHICH card was played and WHEN.
  * ~1s later it lands. Differencing that frame against the one before the
    play shows WHERE.

Card identity plus position is a complete label, produced without anyone
drawing a box. That covers every card we play.

For the opponent we cannot see their hand, so differencing still localises
the new unit but cannot name it. Those need a human to pick from 12 names --
seconds of clicking, not minutes of drawing.

WHAT IS SAVED. Frames at `--fps` (default 4, not 60: consecutive frames at
60fps are near-duplicates and teach a detector nothing while costing disk),
as JPEG, plus a JSONL log with one record per frame and one per detected
play. Nothing is labelled here -- this writes the raw material and the
automatic hints. Turning hints into boxes is `label.py`, next.
"""

import json
import pathlib
import time
from dataclasses import asdict, dataclass, field

import numpy as np

import perceive
import stream
from cards import BY_ID

SESSIONS = pathlib.Path(__file__).parent / "sessions"
DEFAULT_FPS = 4.0
LAND_DELAY = 1.0            # Clash Royale's deploy delay, seconds
DIFF_THRESHOLD = 24         # mean abs channel difference that counts as change


@dataclass
class Play:
    """A card leaving our hand: the automatic half of a label."""
    t: float
    card_id: int
    card: str
    frame_before: int           # last frame before the card was played
    frame_after: int            # first frame at least LAND_DELAY later
    tile: tuple = None          # filled in by differencing, may be None
    source: str = "ours"


@dataclass
class Session:
    name: str
    started: float
    frames: int = 0
    plays: list = field(default_factory=list)


def _hand_change(prev, cur):
    """-> card ids that were in the hand and are no longer. A card is played
    by leaving the hand, which is the one unambiguous signal we get."""
    if prev is None or cur is None:
        return []
    gone = [c for c in prev if c is not None and c not in cur]
    return gone


def record(seconds=200.0, fps=DEFAULT_FPS, name=None, out=SESSIONS,
           on_frame=None):
    """Stream, save frames, and log every card that leaves our hand.

    Returns the Session. Stop early with Ctrl-C; the log is flushed as it
    goes, so an interrupted recording is still usable."""
    from PIL import Image

    name = name or time.strftime("%Y%m%d-%H%M%S")
    d = pathlib.Path(out) / name
    (d / "frames").mkdir(parents=True, exist_ok=True)
    log = (d / "log.jsonl").open("w")
    sess = Session(name=name, started=time.time())
    period = 1.0 / fps
    prev_hand, pending = None, []

    with stream.Stream(restart=True) as s:
        s.wait_first()
        t0 = time.perf_counter()
        next_at = t0
        while time.perf_counter() - t0 < seconds:
            now = time.perf_counter()
            if now < next_at:
                time.sleep(min(0.01, next_at - now))
                continue
            next_at += period
            img = s.latest()
            if img is None:
                continue
            img = img.copy()
            t = now - t0
            idx = sess.frames
            Image.fromarray(img).save(d / "frames" / f"{idx:05d}.jpg", quality=88)

            st = perceive.perceive(img, t=t)
            hand = st.hand
            rec = {"kind": "frame", "i": idx, "t": round(t, 3),
                   "elixir": st.own_elixir, "hand": hand,
                   "our_towers": [round(x, 3) for x in st.own_towers],
                   "enemy_towers": [round(x, 3) for x in st.enemy_towers]}
            log.write(json.dumps(rec) + "\n")

            for card_id in _hand_change(prev_hand, hand):
                p = Play(t=round(t, 3), card_id=card_id,
                         card=BY_ID[card_id].name, frame_before=max(0, idx-1),
                         frame_after=-1)
                pending.append(p)
            # A pending play "lands" once enough time has passed.
            for p in list(pending):
                if t - p.t >= LAND_DELAY:
                    p.frame_after = idx
                    sess.plays.append(p)
                    log.write(json.dumps({"kind": "play", **asdict(p)}) + "\n")
                    pending.remove(p)

            log.flush()
            prev_hand = hand
            sess.frames += 1
            if on_frame:
                on_frame(idx, t, st)

    (d / "session.json").write_text(json.dumps(
        {"name": sess.name, "started": sess.started, "frames": sess.frames,
         "plays": [asdict(p) for p in sess.plays]}, indent=2))
    log.close()
    return sess


def locate_play(session_dir, play: dict, pad: int = 6):
    """Where did a played card land? Difference the frame before the play
    against the frame after it and take the densest cluster of change inside
    the arena. Returns a pixel box, or None if nothing moved enough."""
    from PIL import Image
    from capture import LAYOUT as L

    d = pathlib.Path(session_dir) / "frames"
    a = np.asarray(Image.open(d / f"{play['frame_before']:05d}.jpg")).astype(int)
    b = np.asarray(Image.open(d / f"{play['frame_after']:05d}.jpg")).astype(int)
    h, w = a.shape[:2]
    top, bot = int(L.arena_top*h), int(L.arena_bottom*h)
    lft, rgt = int(L.arena_left*w), int(L.arena_right*w)
    diff = np.abs(b[top:bot, lft:rgt] - a[top:bot, lft:rgt]).mean(axis=2)
    ys, xs = np.nonzero(diff > DIFF_THRESHOLD)
    if len(ys) < 30:
        return None
    H, xe, ye = np.histogram2d(xs, ys,
                               bins=[np.arange(0, rgt-lft+40, 40),
                                     np.arange(0, bot-top+40, 40)])
    i, j = np.unravel_index(H.argmax(), H.shape)
    sel = ((xs >= xe[i]) & (xs < xe[i+1]) & (ys >= ye[j]) & (ys < ye[j+1]))
    x0, x1 = xs[sel].min()+lft-pad, xs[sel].max()+lft+pad
    y0, y1 = ys[sel].min()+top-pad, ys[sel].max()+top+pad
    return int(x0), int(y0), int(x1), int(y1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--secs", type=float, default=200.0,
                    help="a Clash Royale match is 180s plus overtime")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    print(f"recording {a.secs:.0f}s at {a.fps} fps -- play normally, "
          f"every card you play gets logged\n")
    def show(i, t, st):
        if i % 20 == 0:
            print(f"  t={t:6.1f}s  frame {i:4d}  elixir {st.own_elixir:4.1f}  "
                  f"hand {[BY_ID[c].name[:8] for c in st.hand]}")
    sess = record(seconds=a.secs, fps=a.fps, name=a.name, on_frame=show)
    print(f"\n{sess.frames} frames, {len(sess.plays)} of our plays detected")
    for p in sess.plays:
        print(f"   t={p.t:6.1f}s  {p.card}")
    print(f"\nsaved to sessions/{sess.name}/")
