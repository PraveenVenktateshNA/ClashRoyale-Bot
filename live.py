r"""The bot plays: stream -> perceive -> plan -> tap, and the menus around it.

    python live.py --dry-run          # watch and think, never touch the phone
    python live.py --matches 1        # press Battle, play one match, stop
    python live.py --matches 0        # nonstop, until Ctrl-C

Every module this drives was built and measured on its own; this file only
connects them. The budget it has to fit, measured piece by piece:

    scrcpy glass->RAM 222ms + detector 64ms + perceive 0.1ms + plan ~90ms
    + two adb taps ~110ms  =  ~490ms, against Clash Royale's ~1000ms deploy.

THE ACCOUNT IS THE BOT'S. Nobody plays it by hand, so the bot collects its
own training data: every frame is saved, and every card it plays is logged
with the exact card and tile it chose -- a perfect label, better than one
inferred from watching a human. Enemy units still need labelling afterwards.

What it does not do yet, named so nobody mistakes it for done:

  * it does not see enemy PLAYS, only enemy units; the opponent model ticks
    elixir but never subtracts, so it assumes the opponent can always answer;
  * ownership comes from `detect.team_by_badge` (the level badge colour);
  * screens it does not know (chests, offers, popups) are waited out, never
    tapped; after STUCK_LIMIT it saves the screen and stops, so it can be
    taught. Only Battle and the result screen's OK are ever pressed.
"""

import json
import pathlib
import subprocess
import time

import capture
import perceive
import plan
from account import DECK, KING_LEVEL, levels as account_levels
from cards import BY_ID
from sim import Sim
from state import (MATCH_LENGTH, NOOP, OpponentModel, decode_action,
                   elixir_rate)

SESSIONS = pathlib.Path(__file__).parent / "sessions"

# Screen recognition. MEASURED on real frames (OnePlus 11, 2026-12-02), as
# the fraction of matching pixels in each rect, at both 1080x2412 and the
# 540x1206 stream: in-match frames 0.47 pink / 0.00 yellow, the home screen
# 0.00 pink / 0.56 yellow. Thresholds sit near the middle of each gap.
ELIXIR_DROP = (0.205, 0.265, 0.960, 0.995)   # pink drop left of the elixir bar
BATTLE_RECT = (0.36, 0.65, 0.80, 0.85)       # the yellow Battle button
BATTLE_TAP = (0.515, 0.823)                  # its measured centre
# The result screen: two name banners across the arena, the opponent's red
# and ours blue. MEASURED on the first real result screen (2026-12-02): 0.58
# red / 0.66 blue, against at most 0.04 / 0.06 over every other frame saved
# that day (213 home, match and loading frames, plus the fixtures).
#
# The OK button alone was NOT enough: its spot reads 0.71 "OK blue" in a
# match too, because that is the top edge of the blue card tray -- and a
# tap there selects hand slot 1. So the button is only where we tap.
RED_BANNER = (0.30, 0.70, 0.345, 0.380)
BLUE_BANNER = (0.30, 0.70, 0.575, 0.610)
BANNER = 0.30
OK_TAP = (0.501, 0.849)          # measured centre, blue (80, 172, 254)
MATCH_PINK = 0.25
HOME_YELLOW = 0.35

DECIDE_EVERY = 0.25    # seconds between decisions when nothing was played
AFTER_DEPLOY = 0.8     # let the hand and elixir bar catch up before deciding
RECORD_FPS = 4.0
BATTLE_COOLDOWN = 6.0  # never press Battle twice while the game is loading
END_FALLBACK = 30.0    # no match frames this long and no result screen: over anyway
STUCK_LIMIT = 90.0     # seconds on an unknown screen before saving it and stopping
TAP_COOLDOWN = 3.0     # between OK taps, while the button animates in
BLIND_TILE = (9, 26)   # where a card we cannot yet name is played, see below
RUBBLE_RADIUS = 1.5    # tiles around a ruined princess tower where detections are ignored
BLIND_AT = 9.5         # ...and only when elixir would otherwise be wasted
UNKNOWN_EVERY = 15.0   # seconds between saving crops of unnamed hand cards; at
                       # 2s a two-match run saved 340 near-identical files


def _frac(img, rect, pred) -> float:
    h, w = img.shape[:2]
    x0, x1, y0, y1 = rect
    c = img[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].astype(int)
    return float(pred(c[..., 0], c[..., 1], c[..., 2]).mean()) if c.size else 0.0


def _pink(r, g, b):
    return (r > 180) & (b > 150) & (g < 110)


def _yellow(r, g, b):
    return (r > 200) & (g > 140) & (g < 215) & (b < 100)


def _red(r, g, b):
    return (r > 150) & (g < 70) & (b < 110)


def _blue(r, g, b):
    return (b > 150) & (r < 90) & (g > 60) & (g < 170)


def classify(img) -> str:
    """-> "match", "result", "home" or "other" (loading, matchmaking, popups).
    Order matters only in principle: no measured frame trips two tests."""
    if _frac(img, ELIXIR_DROP, _pink) > MATCH_PINK:
        return "match"
    if _frac(img, RED_BANNER, _red) > BANNER and \
            _frac(img, BLUE_BANNER, _blue) > BANNER:
        return "result"
    if _frac(img, BATTLE_RECT, _yellow) > HOME_YELLOW:
        return "home"
    return "other"


def planning_time(t: float) -> float:
    """The match clock as the planner should see it. Past regulation the real
    game goes to overtime, which the sim does not model; left alone, the sim
    would call the match over and every rollout would score zero, so the
    planner would hold forever. Clamp so a full horizon always fits."""
    return min(t, MATCH_LENGTH - plan.HORIZON - 0.5)


def off_rubble(units, enemy_down, own_down, radius=RUBBLE_RADIUS):
    """Drop detections standing on a destroyed princess tower's rubble.

    The fine-tuned detector calls rubble a unit: for over a minute of one
    match it saw an 'enemy Mini P.E.K.K.A' fixed on the enemy's ruined left
    tower and kept attacking that lane. A real unit walking over the rubble
    is ignored for the second it takes to cross, which is the price."""
    import numpy as np
    from state import State
    out = []
    for u in units:
        bad = False
        for team, down in ((-1, enemy_down), (+1, own_down)):
            for (tx, ty), d in zip(State._tower_tiles(team)[:2], down):
                if d and np.hypot(u.x - tx, u.y - ty) <= radius:
                    bad = True
        if not bad:
            out.append(u)
    return out


def decide(img, t: float, enemy: OpponentModel, own_levels, units=None, towers=None):
    """One decision from one frame. Pure apart from the optional detector.

    -> (state, hand_slots, Planned or None, blind_slot or None)

    `hand_slots` is the 4-slot hand with None where no template matched; the
    slot index is what gets tapped, so it must not be compacted. A card we
    cannot name cannot be simulated, so the planner never sees it -- but at
    full elixir, holding it would waste elixir, so `blind_slot` says which
    unnamed card to play at BLIND_TILE instead. Its crop is saved, it gets
    named afterwards, and the play still becomes a label."""
    slots, _, greyed = perceive.read_hand_detail(img)
    st = perceive.perceive(img, planning_time(t), own_levels=own_levels,
                           king_level=KING_LEVEL, enemy=enemy)
    units = list(units or [])
    if towers is not None:              # (own TowerFilter, enemy TowerFilter[, SideTracker])
        st.own_towers = towers[0].update(st.own_towers)
        st.enemy_towers = towers[1].update(st.enemy_towers)
        units = off_rubble(units, towers[1].destroyed(), towers[0].destroyed())
        if len(towers) > 2:
            units = towers[2].update(units)
    st.units = units
    p = plan.plan(Sim.from_state(st, deck=DECK), +1) if st.hand else None
    blind = None
    if (p is None or p.action == NOOP) and st.own_elixir >= BLIND_AT \
            and None in slots:
        blind = slots.index(None)
    st.greyed = greyed
    return st, slots, p, blind


class Recorder:
    """Frames at RECORD_FPS as JPEG, events as JSONL, flushed as they happen
    so a crash or a Ctrl-C keeps everything up to that moment."""

    def __init__(self, root=SESSIONS, name=None):
        import cv2
        self.cv2 = cv2
        self.dir = pathlib.Path(root) / (name or time.strftime("%Y%m%d-%H%M%S"))
        (self.dir / "frames").mkdir(parents=True, exist_ok=True)
        (self.dir / "unknown").mkdir(exist_ok=True)
        self.log = open(self.dir / "log.jsonl", "a")
        self.n = 0
        self.last = -1e9
        self.last_file = None

    def frame(self, img, now, **info):
        if now - self.last < 1.0 / RECORD_FPS:
            return None
        self.last = now
        f = f"frames/{self.n:05d}.jpg"
        self.cv2.imwrite(str(self.dir / f), self.cv2.cvtColor(img, self.cv2.COLOR_RGB2BGR),
                         [self.cv2.IMWRITE_JPEG_QUALITY, 90])
        self.n += 1
        self.last_file = f
        self.event("frame", file=f, **info)
        return f

    def unknown(self, img, slot, t):
        crop = perceive._slot_crop(img, slot)
        p = self.dir / "unknown" / f"t{t:06.1f}_slot{slot}.png"
        self.cv2.imwrite(str(p), self.cv2.cvtColor(crop, self.cv2.COLOR_RGB2BGR))

    def still(self, img, name):
        self.cv2.imwrite(str(self.dir / name), self.cv2.cvtColor(img, self.cv2.COLOR_RGB2BGR))

    def event(self, kind, **info):
        self.log.write(json.dumps({"kind": kind, "wall": time.time(), **info}) + "\n")
        self.log.flush()

    def close(self):
        self.log.close()


PRE_ROLL, POST_ROLL = 3.0, 6.0   # seconds kept either side of a match


def _duration(path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True)
    try:
        return float(out.stdout.strip())
    except ValueError:
        return 0.0


def cut_matches(session_dir, keep_full=True, offset=0.0):
    """One video per match, cut from the run's recording by the start and end
    times logged in log.jsonl, minus `offset` (see `video_offset`, for runs
    logged before the stream timed from its first frame). Stream-copied, so
    it is instant and lossless;
    cuts snap to the nearest keyframe, which PRE_ROLL/POST_ROLL absorb.

    The full-run recording (menus and matchmaking included) is kept by
    default: the user asked for the entire thing. `keep_full=False` removes
    it, but only once every clip exists with a real duration."""
    d = pathlib.Path(session_dir)
    rows = [json.loads(l) for l in open(d / "log.jsonl")]
    starts = {r["n"]: r for r in rows if r["kind"] == "match_start" and "video_s" in r}
    ends = {r["n"]: r for r in rows if r["kind"] == "match_end" and "video_s" in r}
    clips, ok = [], True
    for n, a in sorted(starts.items()):
        b = ends.get(n)
        src = d / a["video"]
        if b is None or b["video"] != a["video"] or not src.exists():
            ok = False          # unfinished match or stream respawned mid-match
            continue
        out = d / f"match_{n:02d}.mkv"
        t0 = max(0.0, a["video_s"] - offset - PRE_ROLL)
        t1 = b["video_s"] - offset + POST_ROLL
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.2f}",
                        "-to", f"{t1:.2f}", "-i", str(src),
                        "-c", "copy", str(out)], check=False)
        if out.exists() and _duration(out) > 1.0:
            clips.append(out)
        else:
            ok = False
    if clips and ok and not keep_full:
        for f in {d / r["video"] for r in starts.values()}:
            f.unlink(missing_ok=True)
    return clips


def video_offset(session_dir) -> float:
    """Seconds by which an OLD run's logged video offsets run late: the time
    from spawning the stream to its first frame, recoverable from the log as
    the first frame event against the timeline implied by match_start. Zero
    for runs recorded after stream.py began timing from the first frame."""
    rows = [json.loads(l) for l in open(pathlib.Path(session_dir) / "log.jsonl")]
    starts = [r for r in rows if r["kind"] == "match_start" and "video_s" in r]
    frames = [r for r in rows if r["kind"] == "frame"]
    if not starts or not frames:
        return 0.0
    spawn = sum(r["wall"] - r["video_s"] for r in starts) / len(starts)
    return max(0.0, frames[0]["wall"] - spawn)


def phone_shape():
    """(h, w) of the real screen: taps go in phone pixels, not stream pixels."""
    out = capture._run(["shell", "wm", "size"]).decode()
    w, h = out.strip().split()[-1].split("x")
    return int(h), int(w)


def run(matches=1, dry_run=False, units=True, seconds=None, verbose=True):
    from stream import Stream
    capture.require_device()
    shape = phone_shape()
    rec = Recorder()
    levels = account_levels()
    say = print if verbose else (lambda *a: None)
    say(f"session {rec.dir}  phone {shape[1]}x{shape[0]}  "
        f"{'DRY RUN, no taps' if dry_run else f'{matches} match(es)'}")

    detect_fn = None
    if units:
        import detect
        detect_fn = detect.detect

    played = 0
    in_match = False
    t0 = enemy = None
    last_battle = last_decide = last_deploy = last_unknown = -1e9
    last_tick = None
    last_match_seen = last_ok = -1e9
    other_since = None
    start = time.perf_counter()

    video = rec.dir / "video.mkv"
    with Stream(record=video) as s:
        s.wait_first(timeout=40)
        try:
            while True:
                now = time.perf_counter()
                if seconds is not None and now - start > seconds:
                    break
                img = s.latest()
                screen = classify(img)

                if screen == "match":
                    last_match_seen = now
                    if not in_match:
                        in_match, t0, enemy, last_tick = True, now, OpponentModel(), now
                        towers = (perceive.TowerFilter(), perceive.TowerFilter()) + \
                            ((detect.SideTracker(),) if detect_fn else ())
                        rec.event("match_start", n=played + 1,
                                  video=str(s.parts[-1].name), video_s=round(now - s.started, 2))
                        say(f"\n== match {played + 1} started")
                    t = now - t0
                    # The opponent's elixir regenerates on the known clock even
                    # though we cannot yet see what they spend it on.
                    enemy.tick(now - last_tick, elixir_rate(t))
                    last_tick = now

                    if now - last_deploy < AFTER_DEPLOY or now - last_decide < DECIDE_EVERY:
                        rec.frame(img, now, t=round(t, 2), screen=screen)
                        time.sleep(0.01)
                        continue
                    last_decide = now

                    found = detect_fn(img) if detect_fn else []
                    st, slots, p, blind = decide(img, t, enemy, levels, found, towers)
                    # Readings are an EVENT, never throttled. They used to ride on
                    # rec.frame, whose 4fps limit the plain frame saver nearly
                    # always used up first: 12 of 999 match frames carried them.
                    rec.frame(img, now, t=round(t, 2), screen=screen)
                    rec.event("reading", t=round(t, 2), frame=rec.last_file,
                              hand=[BY_ID[c].name if c is not None else None for c in slots],
                              greyed=st.greyed,
                              elixir=round(st.own_elixir, 2),
                              own_towers=[round(x, 3) for x in st.own_towers],
                              enemy_towers=[round(x, 3) for x in st.enemy_towers],
                              units=[[BY_ID[u.card_id].name, u.team, round(u.x, 2),
                                      round(u.y, 2)] for u in found])
                    if None in slots and now - last_unknown > UNKNOWN_EVERY:
                        for i, c in enumerate(slots):
                            if c is None:
                                rec.unknown(img, i, t)
                        last_unknown = now

                    action, why = NOOP, None
                    if p is not None and p.action != NOOP:
                        action, why = p.action, f"{p.name} gain {p.gain:+.3f} ({p.ms:.0f}ms)"
                    if action != NOOP:
                        card_id, tx, ty = decode_action(action)
                        say(f"t={t:6.1f}  elixir {st.own_elixir:4.1f}  {why}")
                        rec.event("play", t=round(t, 2), action=int(action),
                                  card=BY_ID[card_id].name, tile=[tx, ty],
                                  gain=round(p.gain, 4), plan_ms=round(p.ms, 1),
                                  hand=[BY_ID[c].name if c is not None else None for c in slots],
                                  dry_run=dry_run)
                        if not dry_run:
                            capture.act(action, slots, shape)
                            last_deploy = time.perf_counter()
                    elif blind is not None:
                        say(f"t={t:6.1f}  elixir {st.own_elixir:4.1f}  "
                            f"blind play: unnamed card in slot {blind} at {BLIND_TILE}")
                        rec.event("blind_play", t=round(t, 2), slot=blind, tile=list(BLIND_TILE),
                                  dry_run=dry_run)
                        rec.unknown(img, blind, t)
                        if not dry_run:
                            capture.deploy(blind, *BLIND_TILE, shape)
                            last_deploy = time.perf_counter()
                    continue

                # ---------------------------------------------- between matches
                # A match is over when the RESULT screen appears. Merely losing
                # sight of the match is not enough: the notification shade pulled
                # down over the game ended match 1 after 6s, 2026-12-02. The
                # fallback only covers a result screen we fail to recognise.
                if in_match and (screen == "result"
                                 or now - last_match_seen > END_FALLBACK):
                    in_match = False
                    played += 1
                    how = ("result screen" if screen == "result"
                           else f"no match frames for {END_FALLBACK:.0f}s")
                    rec.still(img, f"after_match_{played}.png")
                    rec.event("match_end", n=played, how=how,
                              video=str(s.parts[-1].name),
                              video_s=round(now - s.started, 2))
                    say(f"== match {played} ended ({how})")
                elif in_match:
                    rec.frame(img, now, t=round(now - t0, 2), screen=screen)
                    time.sleep(0.02)
                    continue

                h, w = shape
                if screen == "result":
                    if not dry_run and now - last_ok > TAP_COOLDOWN:
                        capture.tap(int(OK_TAP[0] * w), int(OK_TAP[1] * h))
                        last_ok = now
                        rec.event("ok_pressed")
                        say("pressed OK")
                elif screen == "home":
                    if matches and played >= matches:
                        say(f"\nall {played} match(es) played")
                        break
                    if not dry_run and now - last_battle > BATTLE_COOLDOWN:
                        capture.tap(int(BATTLE_TAP[0] * w), int(BATTLE_TAP[1] * h))
                        last_battle = now
                        rec.event("battle_pressed")
                        say("pressed Battle")

                # A screen it does not know -- a chest, an offer, a popup -- is
                # waited out, never tapped blind: a blind tap on the shop is how a
                # bot spends gems. Stuck too long, it saves the screen and stops
                # so the screen can be taught rather than guessed at.
                if screen == "other":
                    other_since = other_since or now
                    if now - other_since > STUCK_LIMIT:
                        rec.still(img, f"stuck_{int(now - start)}s.png")
                        rec.event("stuck", seconds=round(now - other_since, 1))
                        say(f"\nstuck on an unknown screen for {STUCK_LIMIT:.0f}s; "
                            f"saved it to {rec.dir} and stopped")
                        break
                else:
                    other_since = None
                rec.frame(img, now, screen=screen)
                time.sleep(0.05)
        except KeyboardInterrupt:
            # Nonstop runs end with Ctrl-C; the recording must still be
            # finalised and the matches cut, so this is not an error.
            rec.event("stopped", by="ctrl-c")
            say("\nstopped by Ctrl-C")

    rec.close()
    clips = cut_matches(rec.dir)
    for c in clips:
        say(f"match video: {c}")
    say(f"\nsaved {rec.n} frames to {rec.dir}")
    return rec.dir


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--matches", type=int, default=1,
                    help="how many to play; 0 = nonstop until Ctrl-C")
    ap.add_argument("--dry-run", action="store_true",
                    help="perceive and plan, print decisions, never tap")
    ap.add_argument("--no-units", action="store_true",
                    help="skip the detector (towers, elixir and hand only)")
    ap.add_argument("--seconds", type=float, help="stop after this long")
    a = ap.parse_args()
    run(matches=a.matches, dry_run=a.dry_run, units=not a.no_units,
        seconds=a.seconds)
