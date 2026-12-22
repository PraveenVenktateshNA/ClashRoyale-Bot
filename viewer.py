"""A second screen: what the bot sees and thinks, live, on the Mac.

    python viewer.py            # in a second terminal while live.py runs

live.py draws each look into sessions/live_view.jpg (a few times a second);
this window only shows that file. The bot never waits on the window, so
closing or freezing it cannot slow a match down.

On the picture:
  thin grey box        everything the unit finders proposed this frame
  blue / red box       a tracked unit of ours / theirs: name, level, health
  dashed circle        a tracked unit not seen this frame (where it should be)
  yellow cross         where the bot last played a card
Panel on the right: clock, elixir (ours, and our guess of theirs), towers, our
hand, their likely deck and recent plays, and the last decision with the best
options it weighed.
"""
import os
import pathlib
import time

import cv2
import numpy as np

import detect
from cards import BY_ID
from state import decode_action

PATH = pathlib.Path(__file__).parent / "sessions" / "live_view.jpg"
PANEL_W = 380
EVERY = 0.12            # seconds between drawings, ~8 per second

BLUE, RED, GREY, YELLOW, WHITE = (255, 160, 40), (60, 60, 235), (150, 150, 150), (0, 220, 255), (240, 240, 240)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _tile_px(x, y, shape):
    """Tile (x, y) -> frame pixel, the inverse of eyes.to_tile without the feet."""
    L = detect.LAYOUT
    h, w = shape[:2]
    return (int(L.arena_left * w + (x + 0.5) / 18 * (L.arena_right - L.arena_left) * w),
            int(L.arena_top * h + (y + 0.5) / 32 * (L.arena_bottom - L.arena_top) * h))


def _box_px(box, shape):
    """A model-crop box -> frame pixel box."""
    x0, y0, x1, y1 = detect.arena_box(shape)
    sx, sy = (x1 - x0) / detect.MODEL_INPUT[0], (y1 - y0) / detect.MODEL_INPUT[1]
    return int(x0 + box[0] * sx), int(y0 + box[1] * sy), int(x0 + box[2] * sx), int(y0 + box[3] * sy)


def _label(img, text, x, y, color, scale=0.38):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, 1)
    y = max(th + 3, y)
    cv2.rectangle(img, (x, y - th - 3), (x + tw + 3, y + 2), color, -1)
    cv2.putText(img, text, (x + 2, y - 1), FONT, scale, (0, 0, 0), 1, cv2.LINE_AA)


class Panel:
    """Kept by live.py: note() on each decision, draw() on each look."""

    def __init__(self, path=PATH):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.last = 0.0
        self.decision = None
        self.last_play = None           # (card name, x, y, t)
        self.events = []                # recent text lines: their plays, our plays

    def note(self, t, st=None, plan=None, slots=None, played=None, enemy=None):
        """Remember the latest decision so every drawing can show it."""
        if st is not None:
            self.decision = dict(t=t, st=st, plan=plan, slots=slots)
        if played is not None:
            card, x, y = decode_action(played)
            self.last_play = (BY_ID[card].name, x, y, t)
            self.events.append(f"{t:5.1f} we  {BY_ID[card].name} @{x},{y}")
        if enemy is not None:
            self.events.append(f"{t:5.1f} they {enemy}")
        self.events = self.events[-7:]

    def draw(self, img, t=None, seen=(), tracked=(), mind=None, status="match", force=False):
        now = time.perf_counter()
        if not force and now - self.last < EVERY:
            return
        self.last = now
        try:
            self._write(self._render(img, t, seen, tracked, mind, status))
        except Exception as err:            # the view must never cost a match
            print(f"viewer: {err!r}")

    # ------------------------------------------------------------------
    def _render(self, img, t, seen, tracked, mind, status):
        f = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)
        shape = f.shape
        for s in seen:
            x0, y0, x1, y1 = _box_px(s["box"], shape)
            cv2.rectangle(f, (x0, y0), (x1, y1), GREY, 1)
        # tracked units: put each on the nearest box seen this frame
        for u, k in tracked:
            color = BLUE if u.team == +1 else RED
            near = [s for s in seen if abs(s["x"] - k.x) < 1.2 and abs(s["y"] - k.y) < 1.5]
            lvl = f" L{u.level}" if u.level else ""
            text = f"{BY_ID[u.card_id].name}{lvl} {u.hp_frac:.0%}"
            if near:
                s = min(near, key=lambda s: (s["x"] - k.x) ** 2 + (s["y"] - k.y) ** 2)
                x0, y0, x1, y1 = _box_px(s["box"], shape)
                cv2.rectangle(f, (x0, y0), (x1, y1), color, 2)
                _label(f, text, x0, y0 - 2, color)
            else:
                cx, cy = _tile_px(k.x, k.y, shape)
                for a in range(0, 360, 40):
                    cv2.ellipse(f, (cx, cy), (12, 12), 0, a, a + 20, color, 2)
                _label(f, text, cx - 12, cy - 14, color)
        if self.last_play and t is not None and t - self.last_play[3] < 2.5:
            cx, cy = _tile_px(self.last_play[1], self.last_play[2], shape)
            cv2.drawMarker(f, (cx, cy), YELLOW, cv2.MARKER_CROSS, 26, 3)
            _label(f, self.last_play[0], cx + 8, cy - 8, YELLOW)

        p = np.full((shape[0], PANEL_W, 3), 28, np.uint8)
        y = [24]

        def line(text, color=WHITE, scale=0.5, gap=22, bold=1):
            cv2.putText(p, text, (12, y[0]), FONT, scale, color, bold, cv2.LINE_AA)
            y[0] += gap

        def head(text):
            y[0] += 6
            line(text, YELLOW, 0.55, 24, 2)

        if status != "match":
            line("between matches", YELLOW, 0.7, 30, 2)
            line(f"screen: {status}", GREY)
            return np.hstack([f, p])
        line(f"t = {t:5.1f} s", YELLOW, 0.7, 30, 2)
        d = self.decision
        if d:
            st = d["st"]
            line(f"our elixir   {st.own_elixir:4.1f}")
            if mind is not None:
                line(f"their elixir ~{mind.enemy.elixir:4.1f}  (guess)", GREY)
            head("towers  left / right / king")
            line("ours   " + "  ".join(f"{v:4.0%}" for v in st.own_towers), BLUE)
            line("theirs " + "  ".join(f"{v:4.0%}" for v in st.enemy_towers), RED)
            head("our hand")
            for c, g in zip(d["slots"] or [], st.greyed or []):
                line(("  " if not g else "  (") + (BY_ID[c].name if c is not None else "?") + (")" if g else ""),
                     GREY if g else WHITE, 0.48, 20)
        if mind is not None:
            head("their deck (guess)")
            deck = [BY_ID[c].name for c in mind.enemy.likely_deck()]
            for i in range(0, len(deck), 2):
                line("  " + ", ".join(deck[i:i + 2]), RED, 0.45, 19)
        head("recent")
        for e in self.events:
            line("  " + e, WHITE, 0.42, 18)
        if d and d["plan"] is not None:
            pl = d["plan"]
            head(f"decision @ {d['t']:.1f}s ({pl.ms:.0f} ms)")
            line("  " + ("WAIT" if pl.name in ("noop", "NOOP", None) else pl.name), WHITE, 0.48, 20)
            line(f"  {pl.why[:38]}", GREY, 0.42, 18)
            for o in sorted(pl.options, key=lambda o: -o[2])[:5]:
                line(f"  {o[2]:+.3f}  {str(o[0])[:30]}", GREY, 0.42, 18)
        line("", gap=4)
        line(f"units tracked: {len(tracked)}   boxes: {len(seen)}", GREY, 0.42)
        return np.hstack([f, p])

    def _write(self, frame):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_bytes(buf.tobytes())
            os.replace(tmp, self.path)          # the window never reads half a file


def main(path=PATH, height=None):
    name = "Clash bot: what it sees"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    last, shown = None, False
    while True:
        try:
            m = path.stat().st_mtime
        except FileNotFoundError:
            m = None
        if m and m != last:
            img = cv2.imread(str(path))
            if img is not None:
                last = m
                if not shown:
                    h = height or 900
                    cv2.resizeWindow(name, int(img.shape[1] * h / img.shape[0]), h)
                    shown = True
                stale = time.time() - m > 3
                if stale:
                    cv2.putText(img, "no new frames", (12, img.shape[0] - 14), FONT, 0.7, (0, 0, 255), 2)
                cv2.imshow(name, img)
        elif not shown:
            blank = np.full((300, 600, 3), 30, np.uint8)
            cv2.putText(blank, "waiting for live.py ...", (20, 150), FONT, 0.8, WHITE, 2)
            cv2.imshow(name, blank)
        k = cv2.waitKey(60) & 0xFF
        if k in (ord("q"), 27) or cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
