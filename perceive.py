r"""Frame -> State. The input half of the loop.

`capture.py` gives us pixels; `scripted.py` and `plan.py` want a `State`.
This is the translation, and it is the last missing piece before the bot can
play a real match.

It is built in the order of "what can be read without training data":

    elixir        read the bar               no data needed   DONE
    tower HP      bar fill x known max HP    no data needed   DONE
    clock         counted locally            no data needed   DONE
    hand          template match 12 icons    needs 12 crops   DONE (bootstrap)
    units         object detection (YOLO)    needs LABELS     NOT DONE

The first four are deterministic readings of fixed screen furniture. The
fifth is the real project: many small overlapping sprites that animate,
rotate and get tinted by spells, each needing a class AND a position.
Template matching cannot do that; a detector can. See `detect_units`.

WHY FIXED RECTANGLES. Towers do not move, so their HP bars are always in the
same place. The first attempt searched for the bars by colour and failed
twice over -- it latched onto the blue roofs of our own towers and onto the
gold crown emblems stamped on them. Fixed rectangles, verified against a real
frame, are both simpler and more reliable. Every rectangle here is stored as
a fraction of the frame and marked CALIBRATE.

Absolute HP = bar fill fraction x max HP at that tower's king level, and the
maxima (2400 king, 1400 princess at level 1) are confirmed in-game, not
guessed.
"""

import json
import pathlib

import numpy as np

from cards import BY_ID, BY_NAME, N_CARDS, tower_hp
from capture import LAYOUT, Layout
from state import (ELIXIR_MAX, MATCH_LENGTH, OpponentModel, State, Unit,
                   elixir_rate)

TEMPLATE_DIR = pathlib.Path(__file__).parent / "templates"


# --------------------------------------------------------------- geometry

# Tower HP bars, as (x0, x1, y0, y1) fractions. Measured on a OnePlus 11
# frame at 1080x2412 by reading a zoomed crop with pixel rulers.  CALIBRATE
BARS = {
    "enemy_left":  (175/1080, 310/1080,  452/2412,  488/2412),
    "enemy_right": (812/1080, 947/1080,  452/2412,  488/2412),
    "enemy_king":  (476/1080, 654/1080,  226/2412,  262/2412),   # UNVERIFIED
    "our_left":    (175/1080, 310/1080, 1482/2412, 1518/2412),
    "our_right":   (812/1080, 947/1080, 1482/2412, 1518/2412),
    "our_king":    (476/1080, 654/1080, 1776/2412, 1812/2412),
}
# Enemy bars sit ~40 px higher on some towers (the Christmas cake skin on
# 2026-12-22, and many opponents on 2026-12-11): the default box then finds
# nothing and a full tower read as destroyed.
# Searched only when the default box finds no bar.
SKIN_BARS = {
    "enemy_left":  (175/1080, 310/1080,  396/2412,  456/2412),
    "enemy_right": (812/1080, 947/1080,  396/2412,  456/2412),
}
# The enemy king's bar moves too (seen at ~184 on 2026-12-22, box was 226..262),
# and its old box read the cake tower's red icing as a 46% bar. Read it only as
# a bar that starts at the box's left edge, anywhere in this taller band.
KING_BAND = (476/1080, 654/1080, 150/2412, 266/2412)  # our own towers always use our (default) skin; there blue walls fool it
# State wants towers in the order (left, right, king).
OUR_BARS = ("our_left", "our_right", "our_king")
ENEMY_BARS = ("enemy_left", "enemy_right", "enemy_king")

# The elixir bar.                                               CALIBRATE
ELIXIR_RECT = (226/1080, 1041/1080, 2352/2412, 2384/2412)

# Where a hand card's artwork sits, as a box around each slot centre, in
# fractions of the frame.                                       CALIBRATE
CARD_W, CARD_H = 0.135, 0.058


def _rect(img, r):
    h, w = img.shape[:2]
    x0, x1, y0, y1 = r
    return img[int(y0*h):int(y1*h), int(x0*w):int(x1*w)]


# --------------------------------------------------------------- readings

def read_tower_fracs(img, ours: bool):
    """-> [left, right, king] HP fractions in 0..1. A tower with no bar has
    been destroyed, which is what Clash Royale shows: the bar disappears with
    the tower."""
    out = []
    for i, key in enumerate(OUR_BARS if ours else ENEMY_BARS):
        if key == "enemy_king":
            frac = _bar_fill(_rect(img, KING_BAND), ours, anchored=True)
        else:
            frac = _bar_fill(_rect(img, BARS[key]), ours)
        if frac == 0.0 and key in SKIN_BARS:
            frac = _bar_fill(_rect(img, SKIN_BARS[key]), ours, anchored=True)
        # A KING with no bar is undamaged, not dead: Clash Royale only draws
        # the King Tower's bar once it has taken damage, and a destroyed king
        # ends the match, so we would never be reading a frame after that.
        # For a princess tower the opposite holds -- no bar means destroyed.
        if frac == 0.0 and i == 2:
            frac = 1.0
        out.append(frac)
    return out


class TowerFilter:
    """Per-match smoothing of one side's tower readings.

    Towers never heal, so a reading can only go down: each tower's value is
    the running minimum of the median of its last few raw readings. That
    removes both live failures seen on 2026-12-10 -- a destroyed tower read
    as 98% when enemy troops' red HP bars crossed its bar box on the rubble,
    and readings flickering between dead and full -- and makes destruction
    permanent, as it is in the game. The median stops a single bad frame
    (a spell flash over the bar) from dragging the minimum down.
    """
    WINDOW = 5          # raw readings, ~1.4 s at the decision rate

    def __init__(self):
        self.raw = [[], [], []]
        self.value = [1.0, 1.0, 1.0]

    def update(self, fracs):
        for i, f in enumerate(fracs):
            self.raw[i] = (self.raw[i] + [float(f)])[-self.WINDOW:]
            r = self.raw[i]
            zeros = sum(v == 0.0 for v in r)
            # Destruction needs most of the window empty, not just a median:
            # a tower flashing purple under attack reads 0.0 for a frame or
            # two, and a false 0 would be locked in for the rest of the match.
            if len(r) == self.WINDOW and zeros >= self.WINDOW - 1:
                med = 0.0
            else:
                nz = [v for v in r if v > 0.0]
                med = float(np.median(nz)) if nz else self.value[i]
            self.value[i] = min(self.value[i], med)
        return list(self.value)

    def destroyed(self):
        """-> [left, right] princess towers known to be down."""
        return [self.value[0] == 0.0, self.value[1] == 0.0]


def _bar_fill(crop, ours: bool, anchored=False) -> float:
    """Fraction of a tower HP bar that is still coloured.

    The HP number is printed in white ON the bar, so a contiguous run of fill
    is not reliable -- the text breaks it. Leftmost-to-rightmost fill pixel is,
    because the text never extends past the bar's own ends."""
    if crop.size == 0:
        return 0.0
    c = crop.astype(int)
    R, G, B = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    # Only the BRIGHT fill counts. The empty part of our bar is a dull blue
    # with a lighter highlight strip, (89, 122, 160), that the old looser
    # rule took for fill: a tower at 87 HP read as 85%. Fill measured on
    # session 20261210-234903: ours (10..110, 150..220, 220..255); theirs
    # (160..255, 0..125, 40..165) against an empty (90, 48, 72).
    fill = ((B > 200) & (G > 130) & (R < 130) if ours
            else (R > 150) & (R - G > 100) & (B > 30) & (B < 175))
    counts = fill.sum(axis=1)
    if anchored:
        # A tower bar starts at the box's left edge, beside the level crown;
        # red decorations, berries and troops' short bars do not.
        counts = np.where(fill[:, : max(4, crop.shape[1] // 11)].sum(axis=1) >= 2, counts, 0)
        if counts.max() < 2:            # a nearly dead tower's bar is a sliver (94 HP, 2026-12-22)
            return 0.0
    elif counts.max() < 0.15 * crop.shape[1]:
        # Nothing long enough for a bar -- but a nearly dead tower's bar is
        # short too: 153 of 1890 HP is 8% (live 2026-12-22 it read as
        # destroyed and the bot stopped attacking it). A short run that
        # starts at the bar's left edge is still a bar.
        anchored = fill[:, : max(4, crop.shape[1] // 11)].sum(axis=1) >= 2
        short = np.where(anchored, counts, 0)
        if short.max() < 2:
            return 0.0                          # destroyed: no bar at all
        counts = short
    row = int(np.argmax(counts))
    on = np.flatnonzero(fill[row])
    return float(np.clip((on.max() + 1) / crop.shape[1], 0.0, 1.0))


def read_elixir(img) -> float:
    """-> 0..10. The bar is a solid magenta strip that fills left to right."""
    c = _rect(img, ELIXIR_RECT).astype(int)
    if c.size == 0:
        return 0.0
    R, G, B = c[:, :, 0], c[:, :, 1], c[:, :, 2]
    pink = (R > 165) & (B > 150) & (G < 130)
    counts = pink.sum(axis=1)
    if counts.max() < 0.05 * c.shape[1]:
        return 0.0
    row = int(np.argmax(counts))
    on = np.flatnonzero(pink[row])
    frac = (on.max() + 1) / c.shape[1] if len(on) else 0.0
    return float(np.clip(round(frac * ELIXIR_MAX * 2) / 2, 0.0, ELIXIR_MAX))


# --------------------------------------------------------------- the hand

def _slot_crop(img, slot: int, layout: Layout = LAYOUT):
    h, w = img.shape[:2]
    cx, cy = layout.slot_px(slot, w, h)
    half_w, half_h = int(CARD_W * w / 2), int(CARD_H * h / 2)
    return img[max(0, cy-half_h):cy+half_h, max(0, cx-half_w):cx+half_w]


def _signature(crop, bins: int = 6):
    """A small colour histogram, normalised. Robust to the level badge, the
    elixir cost blob and the slight scaling between slots, which exact pixel
    matching is not."""
    if crop.size == 0:
        return np.zeros(bins ** 3, np.float32)
    q = (crop.astype(int) * bins // 256).clip(0, bins - 1)
    idx = q[:, :, 0] * bins * bins + q[:, :, 1] * bins + q[:, :, 2]
    hist = np.bincount(idx.ravel(), minlength=bins ** 3).astype(np.float32)
    n = np.linalg.norm(hist)
    return hist / n if n else hist


def save_templates(img, names, layout: Layout = LAYOUT):
    """Record the four cards currently in hand as reference signatures.
    Call it over several matches until all 12 cards have been seen."""
    TEMPLATE_DIR.mkdir(exist_ok=True)
    store = load_templates()
    for slot, name in enumerate(names):
        if name is None:
            continue
        if name not in BY_NAME:
            raise ValueError(f"unknown card {name!r}")
        store[name] = _signature(_slot_crop(img, slot, layout)).tolist()
    (TEMPLATE_DIR / "hand.json").write_text(json.dumps(store))
    return sorted(store)


def load_templates():
    p = TEMPLATE_DIR / "hand.json"
    return json.loads(p.read_text()) if p.exists() else {}


# A card we cannot afford is drawn in GREY, with a lighter diagonal sweep that
# grows as elixir fills. The colour histogram is useless there -- all eight
# cards collapse into a few grey levels -- so greyed cards are matched by
# SHAPE: the card's luminance, contrast-normalised locally so the washed-out
# sweep still shows its edges. Measured on 437 real grey crops from the first
# two bot matches (2026-12-02): normalising globally misread five nearly
# swept Mini P.E.K.K.As as Fireball; locally, the 5th-percentile margin over
# the runner-up doubled (0.09 -> 0.18) and every hard case checked by eye was
# right. The templates come from the COLOUR crops, so no grey card ever has
# to be collected by hand.
GREY_SATURATION = 40.0    # mean HSV saturation: colour cards 87-179, grey ~0
GREY_MIN_SCORE = 0.30     # below this, a crop caught mid-animation
GREY_MIN_MARGIN = 0.08    # ...or two cards too alike to call
MIN_REAL_GREY = 3         # real grey sightings before they replace colour-derived


def _is_grey(crop) -> bool:
    import cv2
    if crop.size == 0:
        return False
    return float(cv2.cvtColor(crop, cv2.COLOR_RGB2HSV)[..., 1].mean()) < GREY_SATURATION


def _shape_vec(crop):
    """Unit vector of the card art's locally normalised luminance. The border
    and the bottom cost badge are cut off: they are the same on every card."""
    import cv2
    g = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    g = g[int(0.06 * h):int(0.80 * h), int(0.08 * w):int(0.92 * w)]
    g = cv2.resize(g, (48, 60), interpolation=cv2.INTER_AREA)
    x = g - cv2.GaussianBlur(g, (0, 0), 3.5)
    x = x / (np.sqrt(cv2.GaussianBlur(x * x, (0, 0), 3.5)) + 4.0)
    v = cv2.resize(x, (24, 30), interpolation=cv2.INTER_AREA).ravel()
    v = v - v.mean()
    n = np.linalg.norm(v)
    return (v / n if n else v).astype(np.float32)


def save_grey_templates(img, names, layout: Layout = LAYOUT):
    """Shape templates from a frame whose named cards are in COLOUR."""
    TEMPLATE_DIR.mkdir(exist_ok=True)
    store = load_grey_templates()
    for slot, name in enumerate(names):
        if name is None:
            continue
        if name not in BY_NAME:
            raise ValueError(f"unknown card {name!r}")
        store[name] = _shape_vec(_slot_crop(img, slot, layout)).tolist()
    (TEMPLATE_DIR / "hand_grey.json").write_text(json.dumps(store))
    return sorted(store)


def learn_grey_templates(frames, min_score: float = 0.97, layout: Layout = LAYOUT):
    """Shape templates for greyed cards, learned from a match's frames IN
    ORDER, with nothing labelled by hand. Two sources, averaged per card:

      * every confidently read COLOUR sighting, converted to grey;
      * every real GREY sighting, named by the next colour reading of the same
        slot. A greyed card cannot be played, so it stays in its slot until it
        turns colour -- at which point the colour matcher names it.

    The second source matters: the game's grey is not a plain luminance
    conversion. Grey Minions came out light-on-black where converting the
    colour card gives dark-on-black, and colour-only templates never matched
    them. Real grey crops also carry the elixir sweep at every stage.

    One frame is not enough either: a single-frame template (a lifted
    selected card, a frame mid-animation) never matched grey Musketeer."""
    reads = []
    for img in frames:
        ids, scores, greyed = read_hand_detail(img, layout, grey={})
        reads.append((img, ids, scores, greyed))

    # Kept apart, because real grey wins: averaged together, 47 colour
    # sightings of Minions swamped its 5 real grey ones and grey Minions
    # still never matched.
    sums = {"grey": {}, "colour": {}}
    counts = {"grey": {}, "colour": {}}

    def add(kind, name, v):
        sums[kind][name] = sums[kind].get(name, 0) + v
        counts[kind][name] = counts[kind].get(name, 0) + 1

    for slot in range(4):
        pending = []            # grey crops waiting for this slot to turn colour
        for img, ids, scores, greyed in reads:
            crop = _slot_crop(img, slot, layout)
            if greyed[slot]:
                pending.append(_shape_vec(crop))
                continue
            c, sc = ids[slot], scores[slot]
            if c is not None and sc >= min_score:
                name = BY_ID[c].name
                add("colour", name, _shape_vec(crop))
                for v in pending:
                    add("grey", name, v)
            # Anything else in the slot (the empty placeholder while a card
            # is deploying, an unreadable frame) breaks the chain: the pending
            # crops cannot be named safely.
            pending = []

    store = load_grey_templates()
    for name in set(sums["grey"]) | set(sums["colour"]):
        kind = "grey" if counts["grey"].get(name, 0) >= MIN_REAL_GREY else "colour"
        v = sums[kind][name]
        store[name] = (v / np.linalg.norm(v)).tolist()
    TEMPLATE_DIR.mkdir(exist_ok=True)
    (TEMPLATE_DIR / "hand_grey.json").write_text(json.dumps(store))
    return {name: (counts["grey"].get(name, 0), counts["colour"].get(name, 0))
            for name in sorted(set(sums["grey"]) | set(sums["colour"]))}


def load_grey_templates():
    p = TEMPLATE_DIR / "hand_grey.json"
    return json.loads(p.read_text()) if p.exists() else {}


def read_hand_detail(img, layout: Layout = LAYOUT, templates=None, grey=None):
    """-> (ids, scores, greyed): per slot, the card id or None, the match
    score, and whether the card is greyed out (unaffordable right now).

    Greyed cards are read too, so the planner knows its whole hand and can
    plan for a card BEFORE it becomes affordable -- not discover it then."""
    templates = load_templates() if templates is None else templates
    grey = load_grey_templates() if grey is None else grey
    if not templates:
        return [None] * 4, [0.0] * 4, [False] * 4
    names = list(templates)
    mat = np.array([templates[n] for n in names], np.float32)
    gnames = list(grey)
    gmat = np.array([grey[n] for n in gnames], np.float32) if grey else None
    ids, scores, greyed = [], [], []
    for slot in range(4):
        crop = _slot_crop(img, slot, layout)
        is_grey = _is_grey(crop)
        greyed.append(is_grey)
        if is_grey:
            if gmat is None:
                ids.append(None)
                scores.append(0.0)
                continue
            sims = gmat @ _shape_vec(crop)
            order = np.argsort(sims)[::-1]
            best, margin = float(sims[order[0]]), float(sims[order[0]] - sims[order[1]])
            ok = best >= GREY_MIN_SCORE and margin >= GREY_MIN_MARGIN
            ids.append(BY_NAME[gnames[order[0]]].id if ok else None)
            scores.append(best)
            continue
        sims = mat @ _signature(crop)          # both unit-norm: cosine
        best = int(np.argmax(sims))
        ids.append(BY_NAME[names[best]].id if sims[best] > 0.80 else None)
        scores.append(float(sims[best]))
    return ids, scores, greyed


def slot_empty(img, slot: int, layout: Layout = LAYOUT) -> bool:
    """The slot shows the plain blue card back: a card was just played."""
    c = _slot_crop(img, slot, layout).astype(int)
    if c.size == 0:
        return False
    return float(((c[..., 2] > c[..., 0] + 60) & (c[..., 2] > 120)).mean()) > 0.6


class HandMemory:
    """A card stays in its slot until we play it, so a slot we cannot read
    still holds what we last read there. Live 2026-12-22 the reader named
    only a quarter of hand readings: a card half-lit by the elixir sweep
    matches neither the colour nor the grey template."""

    def __init__(self, deck=None):
        self.slots = [None] * 4
        self.deck = list(deck or [])
        self.history = []               # cards we played, oldest first

    def update(self, img, read):
        out = list(read)
        for i, c in enumerate(read):
            if c is not None:
                self.slots[i] = c
            elif slot_empty(img, i):
                self.slots[i] = None
            elif self.slots[i] is not None and self.slots[i] not in read:
                out[i] = self.slots[i]
        # The cycle: the four cards out of hand are the last four played, so
        # a newly dealt card nobody could read is the one card left over.
        gaps = [i for i, c in enumerate(out) if c is None and not slot_empty(img, i)]
        if len(gaps) == 1 and len(self.deck) == 8 and len(self.history) >= 4:
            left = set(self.deck) - set(self.history[-4:]) - set(c for c in out if c is not None)
            if len(left) == 1:
                out[gaps[0]] = self.slots[gaps[0]] = left.pop()
        return out

    def played(self, slot, card=None):
        self.slots[slot] = None
        if card is not None:
            self.history.append(card)


def read_hand(img, layout: Layout = LAYOUT, templates=None):
    """-> [card_id or None] x4, plus the match confidence for each slot."""
    ids, scores, _ = read_hand_detail(img, layout, templates)
    return ids, scores


# --------------------------------------------------------------- units

def detect_units(img):
    """-> list[Unit], via `detect.py`.

    This is the YOLO-shaped hole. The job is many small sprites that overlap,
    animate, rotate and get tinted by spells, each needing a class (which of
    12 cards), a position (converted to a tile via capture.Layout) and a
    health-bar fraction. Template matching is the wrong tool; an object
    detector is the right one, and its cost is not compute -- a YOLOv8n runs
    in 30-60ms on an M1, against a 1021ms capture -- but LABELS.

    The cheap way to get them: the bot knows what it deployed, where and
    when, so its own units can be auto-labelled with no boxes drawn by hand.
    Only the opponent's units need manual work, and pre-labelling those with
    a rough model and correcting is far faster than starting from nothing.
    """
    import detect
    return detect.detect(img)


# --------------------------------------------------------------- assembly

def perceive(img, t: float, own_levels=None, king_level: int = 1,
             enemy: OpponentModel = None, layout: Layout = LAYOUT,
             with_units: bool = False) -> State:
    """Build a State from one frame.

    `t` is the match clock in seconds, counted by the caller rather than read
    off the screen: it is known exactly from when the match started, and
    reading it would mean OCR for a number we already have.

    `enemy` is carried across frames by the caller, because the opponent model
    is accumulated (what they have played, their cycle) and cannot be
    recovered from a single frame.
    """
    st = State(t=t,
               own_elixir=read_elixir(img),
               hand=[c for c in read_hand(img, layout)[0] if c is not None],
               next_card=None,
               units=detect_units(img) if with_units else [],
               own_towers=read_tower_fracs(img, ours=True),
               enemy_towers=read_tower_fracs(img, ours=False),
               enemy=enemy if enemy is not None else OpponentModel(),
               king_level=king_level)
    if own_levels is not None:
        st.own_levels = list(own_levels)
    return st


def absolute_tower_hp(fracs, king_level: int = 1):
    """Fractions -> HP. The maxima are confirmed in-game: 2400 king, 1400
    princess at king level 1."""
    return [round(f * tower_hp(king_level, king=(i == 2)))
            for i, f in enumerate(fracs)]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", help="a .npy frame to read instead of the phone")
    ap.add_argument("--slots", help="write the 4 hand-card crops to this PNG")
    ap.add_argument("--learn", help="4 comma-separated card names for the "
                                    "current hand, saved as templates")
    a = ap.parse_args()

    if a.frame:
        img = np.load(a.frame)
    else:
        import capture
        img = capture.screen()
    print(f"frame {img.shape[1]}x{img.shape[0]}\n")

    ours = read_tower_fracs(img, ours=True)
    theirs = read_tower_fracs(img, ours=False)
    print(f"{'tower':14s} {'frac':>6s} {'HP':>6s}")
    for side, fr in (("ours", ours), ("enemy", theirs)):
        for name, f, hp in zip(("left", "right", "king"), fr,
                               absolute_tower_hp(fr)):
            tag = "DESTROYED" if f == 0.0 else f"{hp:6d}"
            print(f"{side+' '+name:14s} {f:6.3f} {tag:>9s}")
    print(f"\nelixir {read_elixir(img):.1f}")
    ids, scores = read_hand(img)
    print(f"hand   {ids}  confidence {[round(s,2) for s in scores]}"
          + ("   (no templates saved yet)" if not load_templates() else ""))

    if a.slots:
        from PIL import Image
        crops = [_slot_crop(img, s) for s in range(4)]
        hgt = max(c.shape[0] for c in crops)
        wid = sum(c.shape[1] for c in crops) + 30
        sheet = np.zeros((hgt, wid, 3), np.uint8)
        x = 0
        for c in crops:
            sheet[:c.shape[0], x:x+c.shape[1]] = c
            x += c.shape[1] + 10
        Image.fromarray(sheet).save(a.slots)
        print(f"\nwrote {a.slots}: the four hand slots, left to right. "
              f"Name them to save templates.")

    if a.learn:
        names = [n.strip() or None for n in a.learn.split(",")]
        if len(names) != 4:
            raise SystemExit("--learn needs 4 comma-separated names "
                             "(use an empty slot to skip one)")
        print(f"saved templates: {save_templates(img, names)}")
