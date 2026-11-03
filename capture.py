r"""Device plumbing: the only module that talks to a real phone.

Two jobs, and nothing else:

    screen()            a frame, as a numpy array        -- we can see
    deploy(card, x, y)  two taps that play a card        -- we can touch

Everything above this file works on `State` objects and integer actions and
has no idea a phone exists. Everything below is adb. Keeping the boundary
here means the simulator and the real game are interchangeable to the policy,
and that a device problem can never be mistaken for a bot problem.

PLAYING A CARD IS TWO TAPS, not one. Clash Royale needs the card selected in
the hand first, then the tile. So an action `(card_id, x, y)` becomes:

    tap the hand slot holding card_id   <- needs to know the CURRENT hand
    tap the arena tile (x, y)

The hand is observed, not remembered: `deploy` takes the slot index, and the
caller (perception, later) is what knows which slot holds which card. This
module deliberately does not track game state.

CALIBRATION. Screen geometry is stored as fractions of the frame, not pixels,
so it survives a change of device -- but the fractions themselves are guesses
until measured against a real screenshot. `python capture.py --calibrate`
saves a frame with the current grid drawn on it so the numbers can be checked
by eye. Every fraction below is marked CALIBRATE.

Use a throwaway account. Automation is against Supercell's ToS.
"""

import io
import struct
import subprocess
import time
from dataclasses import dataclass, field

import numpy as np

from state import ARENA_H, ARENA_W, NOOP, decode_action

ADB = "adb"
TAP_GAP = 0.08          # seconds between the card tap and the tile tap
CMD_TIMEOUT = 10.0


class DeviceError(RuntimeError):
    """No device, or adb refused. Always a setup problem, never a bot bug."""


# ----------------------------------------------------------------- geometry

@dataclass
class Layout:
    """Where things are on screen, as fractions of the frame. The arena box is
    the full 18x32 playable rectangle.

    MEASURED from a real frame, OnePlus 11 1080x2412, 2026-11-03, by finding
    landmarks in pixels rather than by eye:

      * the playable floor (a bright yellow-green check, measured in lanes
        clear of every tower) runs y 311..1763 with a gap at 1014..1106 where
        the river crosses -- so row 0 starts at 311, rows 15/17 bracket the
        river, and row 32 ends at 1763;
      * the two bridges centre on x 223.5 and 852.5 and sit on tiles 3 and 14,
        11 tiles apart; the floor runs x 19..1057. Both agree on ~57.5px.

    The grid is a LEAST-SQUARES fit through those four landmarks per axis,
    not a fit through any two, because the arena is not a perfect linear grid
    on screen: the far half measures 46.8px per row and the near half 43.7px,
    a ~7% perspective gradient from Clash Royale's tilted camera. No linear
    map removes that; the fit spreads it to a worst case of 12px, under a
    third of a tile. Residuals: row 0 +11.5, row 15 -10.9, row 17 -12.1,
    row 32 +11.5.

    Tiles are NOT square on screen: 57.5px wide against 45.4px tall. Assuming
    square tiles puts every placement in the wrong row.

    Stored as fractions so the numbers survive a change of resolution, but
    they were measured on one device and one aspect ratio. A phone with a
    different aspect ratio needs them re-measured, not rescaled.

    VERIFIED END TO END in a live match, 2026-11-03: deploying hand slot 0 at
    tile (9, 20) put the unit at (9.13, 20.10) -- 0.13 x 0.10 tiles of error,
    confirmed both by image differencing and by eye. The grid is also skin
    independent: it was fitted on one arena's art and verified in a different
    one. Worth re-running the check on a phone with a different aspect ratio,
    or if Supercell ever changes the arena framing."""
    arena_left: float = 0.0187
    arena_right: float = 0.9776
    arena_top: float = 0.1337
    arena_bottom: float = 0.7357
    hand_y: float = 0.918           # vertical centre of the card tray
    hand_x: tuple = (0.314, 0.507, 0.697, 0.887)   # 4 slot centres

    def tile_px(self, x: int, y: int, w: int, h: int):
        """Arena tile (own frame: y=0 is the enemy end) -> pixel centre.
        y increases downward in both frames, so this is a direct linear map."""
        fx = self.arena_left + (x + 0.5) / ARENA_W * (self.arena_right - self.arena_left)
        fy = self.arena_top + (y + 0.5) / ARENA_H * (self.arena_bottom - self.arena_top)
        return int(round(fx * w)), int(round(fy * h))

    def slot_px(self, slot: int, w: int, h: int):
        if not 0 <= slot < len(self.hand_x):
            raise ValueError(f"hand slot {slot} outside 0..{len(self.hand_x) - 1}")
        return int(round(self.hand_x[slot] * w)), int(round(self.hand_y * h))


LAYOUT = Layout()


# ----------------------------------------------------------------- adb

def _run(args, timeout=CMD_TIMEOUT) -> bytes:
    try:
        p = subprocess.run([ADB] + args, capture_output=True, timeout=timeout)
    except FileNotFoundError:
        raise DeviceError("adb not found. brew install android-platform-tools")
    except subprocess.TimeoutExpired:
        raise DeviceError(f"adb {' '.join(args)} timed out after {timeout}s")
    if p.returncode != 0:
        raise DeviceError(f"adb {' '.join(args)} failed: "
                          f"{p.stderr.decode(errors='replace').strip()}")
    return p.stdout


def devices():
    """-> list of serials. Empty means nothing is plugged in and authorised."""
    out = _run(["devices"]).decode(errors="replace").splitlines()
    return [ln.split()[0] for ln in out[1:]
            if ln.strip() and ln.split()[-1] == "device"]


def require_device() -> str:
    found = devices()
    if not found:
        raise DeviceError(
            "no authorised device. Check: USB debugging on, cable in, and "
            "accept the RSA prompt on the phone. Then `adb devices`.")
    return found[0]


# ----------------------------------------------------------------- seeing

def _decode_raw(buf: bytes):
    """`screencap` with no -p writes a small header then raw pixels. Decoding
    that skips a PNG encode on the phone and a decode here, which is most of
    the cost. The header grew a colorspace field in later Android versions,
    so the length is inferred rather than assumed."""
    if len(buf) < 16:
        raise DeviceError(f"screencap returned {len(buf)} bytes")
    w, h, fmt = struct.unpack("<III", buf[:12])
    for header in (12, 16):
        if w * h * 4 == len(buf) - header:
            px = np.frombuffer(buf, dtype=np.uint8, offset=header)
            return px.reshape(h, w, 4)[:, :, :3].copy(), fmt
    raise DeviceError(
        f"screencap header mismatch: {w}x{h} fmt={fmt} but {len(buf)} bytes "
        f"({w * h * 4 + 12} or {w * h * 4 + 16} expected). Use raw=False.")


def screen(raw: bool = True):
    """-> (h, w, 3) uint8 RGB. `raw=False` goes via PNG, which is slower but
    does not care about the header layout at all -- the fallback."""
    if raw:
        img, _ = _decode_raw(_run(["exec-out", "screencap"]))
        return img
    from PIL import Image
    png = _run(["exec-out", "screencap", "-p"])
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


# ----------------------------------------------------------------- touching

def tap(x: int, y: int):
    """A tap at absolute screen pixels."""
    _run(["shell", "input", "tap", str(int(x)), str(int(y))])


def deploy(slot: int, x: int, y: int, shape, layout: Layout = LAYOUT,
           gap: float = TAP_GAP):
    """Play the card in hand `slot` at arena tile (x, y). Two taps.

    `shape` is the frame's (h, w) -- passed in rather than re-captured, so a
    deploy costs two taps and no extra screenshot."""
    if not 0 <= x < ARENA_W or not 0 <= y < ARENA_H:
        raise ValueError(f"tile ({x},{y}) outside the {ARENA_W}x{ARENA_H} arena")
    h, w = shape[:2]
    sx, sy = layout.slot_px(slot, w, h)
    tx, ty = layout.tile_px(x, y, w, h)
    tap(sx, sy)
    time.sleep(gap)
    tap(tx, ty)
    return (sx, sy), (tx, ty)


def act(action: int, hand, shape, layout: Layout = LAYOUT):
    """Execute one of our 6913 action indices on the real phone.

    `hand` is the observed hand as a list of card ids, so the card identity in
    the action can be turned into the slot it currently occupies -- the reason
    actions are (card_identity, tile) and not (hand_slot, tile)."""
    if action is None or action == NOOP:
        return None
    card_id, x, y = decode_action(action)
    if card_id not in hand:
        raise ValueError(f"card {card_id} is not in the observed hand {hand}")
    return deploy(list(hand).index(card_id), x, y, shape, layout)


# ----------------------------------------------------------------- checks

def benchmark(n: int = 10):
    """Capture latency is the project's real-time budget. CR's own deploy
    delay is ~1000ms and the planner needs ~90ms, so this number decides how
    much room is left.

    MEASURED on a OnePlus 11 (1080x2412), 2026-11-03:

        raw  1021ms mean  [922, 1102]
        png  1699ms mean  [1629, 1777]

    Broken down: ~190ms is screencap on the phone, ~900ms is shipping a
    10.4MB raw RGBA frame over a USB 2.0 port at ~11MB/s. A better cable
    cannot help -- the OnePlus 11's port is USB 2.0. Compressing on device
    does not help either: `screencap | gzip -1` reaches 4.5MB but costs the
    saved transfer time back in CPU (~1.0s total, measured).

    This is fine for calibration and for recording training data, which need
    single frames. It is NOT fine for live play, which needs the whole
    see-think-tap loop inside ~1000ms. The fix for that is to stop shipping
    raw frames: `screenrecord --output-format=h264 --size WxH -` emits a
    hardware-encoded stream, turning a frame into tens of KB. Deferred until
    live play is actually the thing being built."""
    out = {}
    for name, kw in (("raw", {"raw": True}), ("png", {"raw": False})):
        try:
            screen(**kw)                      # warm up
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                img = screen(**kw)
                ts.append((time.perf_counter() - t0) * 1e3)
            out[name] = (float(np.mean(ts)), float(np.min(ts)),
                         float(np.max(ts)), img.shape)
        except DeviceError as e:
            out[name] = str(e)
    return out


def calibrate(path="calibration.png", layout: Layout = LAYOUT):
    """Save a screenshot with the tile grid and hand slots drawn on it, so the
    fractions above can be checked against the real screen by eye."""
    from PIL import Image, ImageDraw
    img = screen()
    h, w = img.shape[:2]
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)

    l, r = layout.arena_left * w, layout.arena_right * w
    t, b = layout.arena_top * h, layout.arena_bottom * h
    d.rectangle([l, t, r, b], outline=(0, 255, 0), width=3)
    for i in range(ARENA_W + 1):
        gx = l + i / ARENA_W * (r - l)
        d.line([gx, t, gx, b], fill=(0, 200, 0), width=1)
    for j in range(ARENA_H + 1):
        gy = t + j / ARENA_H * (b - t)
        d.line([l, gy, r, gy], fill=(0, 200, 0), width=1)
    # The river should land on rows 15-16 if the box is right.
    for j in (15, 17):
        gy = t + j / ARENA_H * (b - t)
        d.line([l, gy, r, gy], fill=(0, 160, 255), width=3)
    for slot in range(len(layout.hand_x)):
        sx, sy = layout.slot_px(slot, w, h)
        d.ellipse([sx - 28, sy - 28, sx + 28, sy + 28], outline=(255, 0, 0), width=4)
        d.text((sx - 4, sy - 6), str(slot), fill=(255, 0, 0))
    # Our king tower sits at tile (9, 30); it should land on the real one.
    kx, ky = layout.tile_px(9, 30, w, h)
    d.ellipse([kx - 14, ky - 14, kx + 14, ky + 14], outline=(255, 0, 255), width=4)
    im.save(path)
    return path, (w, h)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--calibrate", action="store_true",
                    help="save calibration.png with the grid drawn on it")
    ap.add_argument("--bench", action="store_true", help="capture latency")
    ap.add_argument("--tap", nargs=2, type=int, metavar=("X", "Y"),
                    help="arena tile to tap, for aim-testing the grid")
    ap.add_argument("--slot", type=int, default=None,
                    help="with --tap: select this hand slot first")
    a = ap.parse_args()

    found = devices()
    print(f"devices: {found or 'NONE -- plug in a phone, enable USB debugging'}")
    if not found:
        raise SystemExit(1)

    img = screen()
    print(f"screen:  {img.shape[1]}x{img.shape[0]}")

    if a.bench:
        for name, r in benchmark().items():
            if isinstance(r, str):
                print(f"{name:4s} failed: {r}")
            else:
                mean, lo, hi, shape = r
                print(f"{name:4s} {mean:6.1f}ms mean  [{lo:.0f}, {hi:.0f}]  {shape}")

    if a.calibrate:
        path, (w, h) = calibrate()
        print(f"wrote {path} ({w}x{h}) -- check: the blue lines should sit on "
              f"the river, the magenta dot on your king tower")

    if a.tap:
        x, y = a.tap
        if a.slot is None:
            px = LAYOUT.tile_px(x, y, img.shape[1], img.shape[0])
            tap(*px)
            print(f"tapped tile ({x},{y}) at pixel {px}")
        else:
            print(f"deployed slot {a.slot} at tile ({x},{y}): "
                  f"{deploy(a.slot, x, y, img.shape)}")
