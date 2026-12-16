r"""The small level badge the game draws over units: side, level, health.

Red for every enemy unit, always; blue for ours once hurt. A bar to the right
of the badge shows the health left, and is missing while the unit is unhurt.
So the badges alone say where every enemy is, even one no detector knows.

Found by template matching, two passes: an average badge per colour finds the
places, then one template per digit confirms them and reads the level.
Colour rules were tried first and found none of them: the digit and JPEG blur
leave too little pure colour in an 18 px square.
"""
import functools
import pathlib

import numpy as np

FILE = pathlib.Path(__file__).parent / "templates" / "badges.npz"
R = 10                  # templates are 20x20, in the 568x896 crop
COARSE, FINE, LEVEL = 0.50, 0.72, 0.80
TEAMS = {"red": -1, "blue": +1}


@functools.lru_cache(maxsize=1)
def _templates():
    z = np.load(FILE)
    out = {}
    for colour in TEAMS:
        ds = {int(k.split("_")[1]): z[k].astype(np.float32) for k in z.files if k.startswith(colour)}
        out[colour] = (np.mean(list(ds.values()), 0).astype(np.float32), ds)
    return out


def find(crop):
    """-> [{"x","y" (centre), "team", "level" or None, "score", "bar" (px), "hp"}]"""
    import cv2
    c = crop.astype(np.float32)
    a = crop.astype(np.int16)
    half = cv2.resize(c, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    out = []
    for colour, (mean, digits) in _templates().items():
        m = cv2.matchTemplate(half, cv2.resize(mean, (R, R), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        peak = (m >= COARSE) & (m >= cv2.dilate(m, np.ones((5, 5), np.uint8)))
        for yy, xx in zip(*(2 * v for v in np.nonzero(peak))):
            y0, x0 = max(0, yy - 3), max(0, xx - 3)
            win = c[y0:yy + 2 * R + 3, x0:xx + 2 * R + 3]
            best = (-1.0, None, xx, yy)
            for d, t in digits.items():
                r = cv2.matchTemplate(win, t, cv2.TM_CCOEFF_NORMED)
                i, j = np.unravel_index(int(r.argmax()), r.shape)
                if r[i, j] > best[0]:
                    best = (float(r[i, j]), d, x0 + j, y0 + i)
            s, d, x, y = best
            if s < FINE:
                continue
            bar, hp = _bar(a, x + 2 * R - 1, y + R, TEAMS[colour])
            out.append(dict(x=x + R, y=y + R, team=TEAMS[colour], level=d if s >= LEVEL else None,
                            score=s, bar=bar, hp=hp))
    out.sort(key=lambda b: -b["score"])
    keep = []
    for b in out:
        if all(abs(b["x"] - k["x"]) > 8 or abs(b["y"] - k["y"]) > 8 for k in keep):
            keep.append(b)
    return keep


def _bar(a, x, y, team):
    """Read right from the badge's edge. -> (length px, share filled)."""
    best = (0, 1.0)
    for yy in range(y - 2, y + 3):
        row = a[yy, x:x + 75] if 0 <= yy < a.shape[0] else a[0, :0]
        if not len(row):
            continue
        r, g, b = row[:, 0], row[:, 1], row[:, 2]
        if team == -1:
            full = (r > 150) & (r - g > 90) & (b < 190)
            empty = (r > 40) & (r < 130) & (g < 62) & (b > 25) & (b < 105) & (b >= g)
        else:
            full = (b > 180) & (r < 160) & (g > 110) & (b - r > 60)
            empty = (b > 60) & (b < 140) & (r < 90) & (g < 110) & (b - r > 20)
        full = full | ((r > 200) & (g > 190) & (b > 200))       # flashes white when hit
        last = fill = miss = 0
        for i in range(len(row)):
            if full[i] or empty[i]:
                last, miss = i + 1, 0
                if full[i]:
                    fill = i + 1
            else:
                miss += 1
                if miss > (4 if last < 4 else 2):       # the badge's own dark rim comes first
                    break
        if last > best[0]:
            best = (last, fill / last)
    return best if best[0] >= 16 else (0, 1.0)


def under(b):
    """Where the unit wearing this badge should be: a box just below it."""
    cx = b["x"] + (b["bar"] / 2 if b["bar"] else 0)
    r = max(24.0, 0.62 * (b["bar"] + 18)) if b["bar"] else 24.0
    top = b["y"] + 8
    return [max(0.0, cx - r), top, min(568.0, cx + r), min(896.0, top + 2.1 * r)]
