r"""Unit detection, first version: one detector, 12 cards. The bot now sees
with eyes.py, which uses this module's weights, crop geometry and constants.

Uses a pretrained Clash Royale YOLOv8 detector rather than one we trained.
SudhishNeel/clash-royale-detector on Hugging Face was built from ~19k
hand-verified tracks off YouTube plus 30k synthetic arena frames, covers 174
classes, and reports 0.839 mAP50 on phone frames. All 12 of our Arena 1 cards
are in its class list, so the expensive part of this project -- recording and
labelling matches -- is already done by someone else.

TWO CORRECTIONS WE APPLY, because we know things the model does not.

1. CLASS RESTRICTION. The model can name any of 174 cards. At 0-400 trophies
   the opponent owns exactly what we own: the Training Camp 8 plus the four
   Goblin Stadium unlocks. On a real frame the raw model called an Arena 1
   unit `electro-giant`, which is impossible here. Restricting the class set
   turns that from a wrong answer into the right one, for free, and costs
   nothing if we later widen the arena.

2. ARENA CROP. The model expects a 568x896 crop whose source aspect is
   0.647 -- read from the dataset's own layout.json, which records the crop
   box per video, not guessed. Our calibrated arena rect is 0.713, so it is
   ~10% short vertically; feeding it unchanged squashes every sprite in the
   resize. `arena_box` grows our rect to 0.647 instead.

HONEST STATUS. On our one labelled frame the model found every tower at
0.86-0.97 but only about half the units, and the crop sweep that produced
this module was crude. This is a strong starting point, not a finished
detector: the fallback, if recall stays low, is to fine-tune these weights on
a few hundred of our own frames, which `record.py` can gather while you play
normally. Fine-tuning from here is hours, not the weeks that training from
scratch would be.
"""

import pathlib

import numpy as np

from capture import LAYOUT, Layout
from cards import BY_NAME, CARDS
from state import ARENA_H, ARENA_W, Unit

BASE_WEIGHTS = pathlib.Path(__file__).parent / "models" / "cr_yolov8_v8.pt"
# Fine-tuned on our own labelled Arena 1 frames (train_own.py). On the
# held-out match 7 it names 64% of units right at CONF, against 30% for the
# base model. Not in git (weights never are): without it we fall back.
OWN_WEIGHTS = pathlib.Path(__file__).parent / "models" / "cr_own_a1.pt"
WEIGHTS = OWN_WEIGHTS if OWN_WEIGHTS.exists() else BASE_WEIGHTS
MODEL_INPUT = (568, 896)        # what the detector was trained on
CONF = 0.25

# The aspect ratio of the crop the detector was trained on, read from the
# dataset's own layout.json rather than guessed: it records the crop box used
# for each source video, and across sources the shape is constant.
#
#     1280x720 source -> crop 433.6x669.4 -> 0.648
#     720x1030 source -> crop 503.3x778.0 -> 0.647
#
# Our calibrated arena rect is 1036x1452 = 0.713, so it is about 10% short
# vertically against what the model expects. Feeding it a 0.713 crop squashes
# every sprite by 10% in the resize to 568x896, which is exactly the kind of
# distortion a detector is sensitive to. `arena_box` expands our rect
# vertically to hit this instead of using a hand-tuned margin.
TRAIN_ASPECT = 0.647

# Their class name for each of our cards. Their set is singular where ours is
# plural ("archer" vs "Archers") because a box is one unit, not one card.
CLASS_OF = {
    "Knight": "knight", "Archers": "archer", "Arrows": "arrows",
    "Giant": "giant", "Musketeer": "musketeer", "Mini P.E.K.K.A": "mini-pekka",
    "Fireball": "fireball", "Minions": "minion", "Spear Goblins": "spear-goblin",
    "Goblins": "goblin", "Goblin Hut": "goblin-hut", "Goblin Cage": "goblin-cage",
}
CARD_OF = {v: BY_NAME[k].id for k, v in CLASS_OF.items()}
# Our fine-tuned weights (train_detector.py) name classes after the cards
# themselves, so accept both vocabularies: swapping weights must not silently
# turn every detection into an unknown class.
CARD_OF.update({k: BY_NAME[k].id for k in CLASS_OF})

# Things the detector reports that are not units: UI furniture and the
# deploy indicator. `clock` is the circle under a card that is landing --
# useful one day for spotting the opponent's deploys, but not a unit.
NOT_UNITS = {"clock", "elixir", "dirt", "king-tower", "queen-tower",
             "cannoneer-tower", "dagger-duchess-tower"}

_model = None


def load(weights=WEIGHTS):
    global _model
    if _model is None:
        if not pathlib.Path(weights).exists():
            raise FileNotFoundError(
                f"{weights} missing. Download it with:\n  curl -L -o {weights} "
                f"https://huggingface.co/SudhishNeel/clash-royale-detector"
                f"/resolve/main/v8/best.pt")
        from ultralytics import YOLO
        _model = YOLO(str(weights))
    return _model


def arena_box(shape, layout: Layout = LAYOUT, aspect: float = TRAIN_ASPECT):
    """-> (x0, y0, x1, y1), our arena rect grown to the detector's aspect.

    Grown symmetrically in whichever direction is short, so the arena stays
    centred and tile positions still map linearly. Clamped to the frame."""
    h, w = shape[:2]
    x0, x1 = layout.arena_left * w, layout.arena_right * w
    y0, y1 = layout.arena_top * h, layout.arena_bottom * h
    bw, bh = x1 - x0, y1 - y0
    if aspect is not None:
        if bw / bh > aspect:            # too wide: add height
            grow = (bw / aspect - bh) / 2
            y0, y1 = y0 - grow, y1 + grow
        else:                           # too tall: add width
            grow = (bh * aspect - bw) / 2
            x0, x1 = x0 - grow, x1 + grow
    return (max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1)))


def allowed_classes(deck=None):
    """Class names the opponent could possibly field. Arena 1 means our own
    12; widen this the moment the deck or the arena does."""
    cards = CARDS[:12] if deck is None else [c for c in CARDS if c.id in deck]
    return {CLASS_OF[c.name] for c in cards} | {c.name for c in cards}


def detect(img, layout: Layout = LAYOUT, conf: float = CONF, deck=None,
           restrict: bool = True, aspect: float = TRAIN_ASPECT):
    """-> list[Unit] in OUR tile coordinates.

    Team comes from the level badge drawn above each unit -- see
    `team_by_badge`. (It used to be the arena half a unit stood in, which
    flipped every unit that crossed the river: an enemy Giant hitting our
    tower was "ours" and got ignored.)
    """
    from PIL import Image
    m = load()
    names = allowed_classes(deck) if restrict else None

    x0, y0, x1, y1 = arena_box(img.shape, layout, aspect)
    crop = img[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    small = np.asarray(Image.fromarray(crop).resize(MODEL_INPUT))
    res = m.predict(small, imgsz=800, conf=conf, verbose=False)[0]

    out, dropped = [], []
    for b, c, p in zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf):
        name = m.names[int(c)]
        if name in NOT_UNITS:
            continue
        # A class we cannot field is a MISLABELLED unit, not an absent one.
        # Filtering it deletes a real detection: on our test frame the card
        # we had just deployed came back as `electro-giant` at 0.72 and
        # restriction removed it outright, trading a wrong name for a blind
        # spot. Until the second-stage classifier lands, record the loss
        # rather than hide it.
        if name not in CARD_OF or (names is not None and name not in names):
            dropped.append((name, float(p)))
            continue
        bx0, by0, bx1, by1 = [float(v) for v in b]
        px = (bx0 + bx1) / 2 / MODEL_INPUT[0] * cw
        py = (by0 + by1) / 2 / MODEL_INPUT[1] * ch
        tx = (px + x0 - layout.arena_left * img.shape[1]) / \
             ((layout.arena_right - layout.arena_left) * img.shape[1]) * ARENA_W - 0.5
        ty = (py + y0 - layout.arena_top * img.shape[0]) / \
             ((layout.arena_bottom - layout.arena_top) * img.shape[0]) * ARENA_H - 0.5
        tx = float(np.clip(tx, 0, ARENA_W - 1))
        ty = float(np.clip(ty, 0, ARENA_H - 1))
        out.append(Unit(card_id=CARD_OF[name], team=team_by_badge(small, (bx0, by0, bx1, by1)),
                        x=tx, y=ty, hp_frac=1.0))
    detect.last_dropped = dropped
    return out


# Level badge colours in the 568x896 crop, measured on match 7 of session
# 20261202-235752: enemy crimson ~(150-200, 25-50, 65-100), ours sky blue.
def _badge_masks(rgb):
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    red = (R > 130) & (G < 70) & (B > 40) & (B < 135) & (R - B > 50)
    blue = (B > 170) & (R < 120) & (G > 100) & (G < 215) & (B - R > 80)
    return red, blue


def team_by_badge(small, box) -> int:
    """+1 ours, -1 theirs, from the level badge nearest the top of the box.

    Clash Royale draws a small level badge above every unit: red for the
    opponent's, always; blue for ours, but only once the unit has taken
    damage. So the nearest badge decides, and no badge at all means ours.
    On the hand-labelled match 7 this gets 142 of 158 units right, against
    66 for the arena-half rule; on our own units from matches 1-6, which it
    was not tuned on, 291 of 314.
    """
    import cv2
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    H, W = small.shape[:2]
    rx0, rx1 = int(max(0, x0 - 0.35 * w)), int(min(W, x1 + 0.35 * w))
    ry0, ry1 = int(max(0, y0 - 0.7 * h - 14)), int(min(H, y0 + 0.55 * h))
    if rx1 <= rx0 or ry1 <= ry0:
        return +1
    red, blue = _badge_masks(small[ry0:ry1, rx0:rx1].astype(int))
    cx, top = (x0 + x1) / 2 - rx0, y0 - ry0
    best = None
    for team, m in ((-1, red), (+1, blue)):
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, _, st, cen = cv2.connectedComponentsWithStats(m)
        for i in range(1, n):
            bw, bh, a = st[i][2], st[i][3], st[i][4]
            if a >= 12 and 0.5 < bh / bw < 2.0 and 5 <= bw <= 30:
                d = float(np.hypot(cen[i][0] - cx, cen[i][1] - top))
                if best is None or d < best[0]:
                    best = (d, team)
    return best[1] if best else +1


class SideTracker:
    """Smooth each unit's side over time: a unit never changes team.

    The badge rule is right ~90% of the time on single frames, but its misses
    are scattered -- an enemy Giant read -1, +1, -1 on consecutive frames --
    so each detection is matched to the nearest unit of the previous frame
    (within MATCH tiles) and takes the majority of that track's last VOTES
    readings. A new unit starts with its own reading."""
    MATCH = 2.0
    VOTES = 7

    def __init__(self):
        self.tracks = []        # [{"x","y","votes":[..]}]

    def update(self, units):
        used, new_tracks, out = set(), [], []
        for u in units:
            best, bd = None, self.MATCH
            for i, t in enumerate(self.tracks):
                d = float(np.hypot(t["x"] - u.x, t["y"] - u.y))
                if i not in used and d <= bd:
                    best, bd = i, d
            votes = ([] if best is None else self.tracks[best]["votes"]) + [u.team]
            votes = votes[-self.VOTES:]
            if best is not None:
                used.add(best)
            new_tracks.append({"x": u.x, "y": u.y, "votes": votes})
            team = 1 if sum(votes) >= 0 else -1
            out.append(Unit(card_id=u.card_id, team=team, x=u.x, y=u.y,
                            hp_frac=u.hp_frac))
        self.tracks = new_tracks
        return out


def team_by_half(ty: float) -> int:
    """+1 (ours) in the bottom half, -1 (theirs) in the top.

    The detector reports no team, and the game draws both sides' units
    identically apart from a small flag. A unit that has crossed the river is
    therefore attributed to the wrong side until it is killed or reaches a
    tower. Replacing this with a real signal -- the HP-bar colour above each
    unit, blue for ours and red for theirs -- is the obvious next improvement.
    """
    return +1 if ty >= ARENA_H / 2 else -1


if __name__ == "__main__":
    import argparse
    from PIL import Image
    from cards import BY_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", default="fixtures/deploy_1080x2412.png")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--all", action="store_true", help="do not restrict classes")
    a = ap.parse_args()

    img = np.asarray(Image.open(a.frame).convert("RGB"))
    units = detect(img, conf=a.conf, restrict=not a.all)
    print(f"{len(units)} units in {a.frame}\n")
    if getattr(detect, "last_dropped", None):
        print("DROPPED (detected, but a card we cannot face here):")
        for n, p in detect.last_dropped:
            print(f"   {n:22s} {p:.2f}   <- a real unit we are now blind to")
        print()
    print(f"{'card':16s} {'team':>5s} {'tile':>12s}")
    for u in sorted(units, key=lambda u: u.y):
        side = "ours" if u.team == +1 else "enemy"
        print(f"{BY_ID[u.card_id].name:16s} {side:>5s}  ({u.x:4.1f},{u.y:4.1f})")
