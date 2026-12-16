"""Read the result screen: crowns for each side, so every match has an outcome.

Each name banner has three crown cushions above it; a won crown is gold. The
blue banner slides in, so its own top edge is found first and the cushions are
looked for just above it.
"""
import numpy as np

SLOTS = ((0.15, 0.36), (0.39, 0.61), (0.64, 0.85))
GOLD_MIN = 0.10


def _gold(a):
    r, g, b = (a[..., i].astype(int) for i in range(3))
    return (r > 200) & (g > 120) & (g < 215) & (b < 110) & (r - b > 110)


def _banner_top(img, colour, lo, hi):
    """First row (fraction) in [lo, hi] where the name banner spans the middle."""
    h, w = img.shape[:2]
    c = img[int(lo * h):int(hi * h), int(0.30 * w):int(0.70 * w)].astype(int)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    m = (b > 150) & (r < 90) & (g > 60) & (g < 170) if colour == "blue" else (r > 150) & (g < 70) & (b < 110)
    rows = np.flatnonzero(m.mean(1) > 0.6)
    return None if not len(rows) else lo + rows[0] / h


def read_crowns(img):
    """-> (ours, theirs), or None when the banners are not both in place."""
    h, w = img.shape[:2]
    blue, red = _banner_top(img, "blue", 0.45, 0.68), _banner_top(img, "red", 0.28, 0.45)
    if blue is None or red is None:
        return None
    out = []
    for top in (blue, red):
        band = img[int(max(0, top - 0.085) * h):int((top - 0.005) * h)]
        out.append(sum(_gold(band[:, int(a * w):int(b * w)]).mean() > GOLD_MIN for a, b in SLOTS))
    return tuple(int(v) for v in out)
