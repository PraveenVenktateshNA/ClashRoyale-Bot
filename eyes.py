r"""Finding and naming units: two models with one job each.

    find   both detectors propose boxes; overlapping ones are merged. What they
           call the thing only matters as a vote.
    badge  the level badge over a unit gives its side, level and health, and
           an enemy badge with no box under it is a unit both detectors
           missed, so a box is made for it.
    name   a crop classifier (DINOv2) names each box.

Why: on match 7 the two detectors together find 88% of units against 75% for
ours alone, and the classifier names them better than either. Adding a card
means teaching the classifier from crops, not retraining a detector.
"""
import pathlib
import re

import numpy as np

import badges
import detect
from cards import CARDS, IS_SPELL

ROOT = pathlib.Path(__file__).parent
CLASSIFIER = ROOT / "models" / "hf" / "crop_classifier" / "model.pt"
# The classifier's last layer, continued on 11,000 crops from our own matches
# (tools/train_crop_head.py): it had never seen our phone's Archers.
OWN_HEAD = ROOT / "models" / "crop_head_own.pt"
CROP = 112

# Detector / classifier names whose card is not just the name with a plural.
SPECIAL = {
    "mini-pekka": "Mini P.E.K.K.A", "pekka": "P.E.K.K.A.", "archer": "Archers", "hog": "Hog Rider",
    "elite-barbarian": "Elite Barbarians", "guard": "Guards", "zappy": "Zappies", "royal-hog": "Royal Hogs",
    "rascal-boy": "Rascals", "rascal-girl": "Rascals", "golemite": "Ice Golem", "lava-pup": "Minions",
    "goblin-brawler": "Lumberjack", "phoenix-big": "Phoenix", "phoenix-small": "Phoenix",
    "elixir-golem-big": "Elixir Golem", "elixir-golem-mid": "Elixir Golem", "elixir-golem-small": "Elixir Golem",
    "the-log": "The Log", "wall-breaker": "Wall Breakers", "baby-goblin": "Goblins", "minion-giant": "Mega Minion",
    "royal-recruit": "Royal Recruits", "skeleton-dragon": "Skeleton Dragons", "x-bow": "X-Bow",
}
NOT_A_UNIT = {"clock", "elixir", "dirt", "axe", "bomb", "goblin-ball", "king-tower", "queen-tower",
              "cannoneer-tower", "dagger-duchess-tower", "drop", "phoenix-egg", "skeleton-king-skill",
              "royal-chef", "terry", "royal-guardian"}
_BY_KEY = {re.sub(r"[^a-z]", "", c.name.lower()): c.id for c in CARDS}


def card_of(slug):
    """Class name -> card id, or None for things that are not a unit."""
    base = re.sub(r"-(evolution|hero)$", "", slug)
    if base in NOT_A_UNIT or "bar" in base.split("-") or base.endswith("tower-bar"):
        return None
    if base in SPECIAL:
        base = SPECIAL[base]
    key = re.sub(r"[^a-z]", "", base.lower())
    return _BY_KEY.get(key, _BY_KEY.get(key + "s"))


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


class Classifier:
    def __init__(self, path=CLASSIFIER, device=None):
        import torch
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.classes = ck["classes"]
        m = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True,
                           skip_validation=True, pretrained=False)
        m.load_state_dict(ck["backbone"])
        head = torch.nn.Linear(384, len(self.classes))
        head.load_state_dict(torch.load(OWN_HEAD, map_location="cpu", weights_only=True)["head"]
                             if OWN_HEAD.exists() else ck["head"])
        self.body, self.head = m.eval().to(self.device), head.eval().to(self.device)

    def batch(self, img, boxes):
        import cv2
        H, W = img.shape[:2]
        xs = np.zeros((len(boxes), CROP, CROP, 3), np.float32)
        for k, b in enumerate(boxes):
            cx, cy, s = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(4.0, max(b[2] - b[0], b[3] - b[1]) / 2)
            x0, y0, x1, y1 = int(cx - s), int(cy - s), int(cx + s), int(cy + s)
            pad = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
            a, c, d, e = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
            if d > a and e > c:
                pad[c - y0:e - y0, a - x0:d - x0] = img[c:e, a:d]
            xs[k] = cv2.resize(pad, (CROP, CROP), interpolation=cv2.INTER_LINEAR)
        xs = (xs / 255 - np.float32([.485, .456, .406])) / np.float32([.229, .224, .225])
        return self.torch.from_numpy(xs.transpose(0, 3, 1, 2))

    def features(self, img, boxes):
        with self.torch.no_grad():
            return self.body(self.batch(img, boxes).to(self.device))

    def __call__(self, img, boxes):
        """-> probabilities [n, classes]."""
        if not len(boxes):
            return np.zeros((0, len(self.classes)), np.float32)
        with self.torch.no_grad():
            return self.torch.softmax(self.head(self.features(img, boxes)), 1).cpu().numpy()


class Eyes:
    """crop (568x896 model crop) -> [{"box", "slug", "p", "found", "votes"}]"""

    def __init__(self, conf=0.12, merge=0.55):
        from ultralytics import YOLO
        self.finders = [YOLO(str(w)) for w in (detect.OWN_WEIGHTS, detect.BASE_WEIGHTS) if pathlib.Path(w).exists()]
        self.classifier = Classifier()
        self.conf, self.merge = conf, merge

    def find(self, crop):
        boxes = []
        for m in self.finders:
            r = m.predict(crop, imgsz=800, conf=self.conf, verbose=False,
                          device=self.classifier.device)[0]
            for b, k, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                name = m.names[int(k)]
                if card_of(name) is None:
                    continue
                boxes.append((b, name, p))
        out = []
        for b, name, p in sorted(boxes, key=lambda d: -d[2]):
            same = next((o for o in out if iou(o["box"], b) >= self.merge), None)
            if same is None:
                out.append({"box": b, "found": p, "votes": [(name, p)]})
            else:
                same["votes"].append((name, p))
        return out

    @staticmethod
    def wear(found, marks):
        """Give each badge to the box it sits on; enemy badges left over get a
        box of their own. A badge is drawn at the unit's head, centred, or at
        the left end of the health bar once there is one."""
        pairs = []
        for i, b in enumerate(marks):
            hx = b["x"] + (b["bar"] / 2 if b["bar"] else 0)
            for j, f in enumerate(found):
                x0, y0, x1, y1 = f["box"]
                w, h = x1 - x0, y1 - y0
                dx, dy = abs(hx - (x0 + x1) / 2), b["y"] - y0
                if dx < 0.5 * w + 4 and -0.35 * h - 14 < dy < 0.45 * h:
                    pairs.append((dx / w + abs(dy + 6) / h, i, j))
        used = set()
        for _, i, j in sorted(pairs):
            if i in used or "badge" in found[j]:
                continue
            found[j]["badge"] = marks[i]
            used.add(i)
        for i, b in enumerate(marks):
            if i not in used and b["team"] == -1:
                found.append({"box": badges.under(b), "found": 0.0, "votes": [], "badge": b})
        return found

    def __call__(self, crop):
        found = self.wear(self.find(crop), badges.find(crop))
        probs = self.classifier(crop, [f["box"] for f in found])
        for f, p in zip(found, probs):
            f["probs"] = p
            f["slug"], f["p"] = self.classifier.classes[int(p.argmax())], float(p.max())
        return found


# --------------------------------------------------------------- to tiles

FEET = 0.2      # a unit stands this share of its height below the box centre


def to_tile(box, shape, layout=detect.LAYOUT):
    """A model-crop box -> the tile (x, y) the unit stands on. FEET measured on
    163 of our own plays: without it a Knight reads 0.52 tiles ahead of the
    tile it was placed on, Archers 0.24, a Giant 0.62."""
    x0, y0, x1, y1 = detect.arena_box(shape)
    h, w = shape[:2]
    px = x0 + (box[0] + box[2]) / 2 / detect.MODEL_INPUT[0] * (x1 - x0)
    py = y0 + ((box[1] + box[3]) / 2 + FEET * (box[3] - box[1])) / detect.MODEL_INPUT[1] * (y1 - y0)
    return ((px - layout.arena_left * w) / ((layout.arena_right - layout.arena_left) * w) * 18 - 0.5,
            (py - layout.arena_top * h) / ((layout.arena_bottom - layout.arena_top) * h) * 32 - 0.5)


class Watcher:
    """Frame -> sightings for tracker.Tracker."""

    def __init__(self, eyes=None):
        self.eyes = eyes or Eyes()
        cards = [card_of(c) for c in self.eyes.classifier.classes]
        self.units = {}
        for i, c in enumerate(cards):
            if c is not None and not IS_SPELL[c]:
                self.units.setdefault(c, []).append(i)
        self.junk = [i for i, c in enumerate(cards) if c is None or IS_SPELL[c]]

    def look(self, img):
        from PIL import Image
        x0, y0, x1, y1 = detect.arena_box(img.shape)
        crop = np.asarray(Image.fromarray(img[y0:y1, x0:x1]).resize(detect.MODEL_INPUT))
        return self.sightings(self.eyes(crop), img.shape)

    def sightings(self, found, shape):
        out = []
        for f in found:
            p = f["probs"]
            cards = {c: float(p[ix].sum()) for c, ix in self.units.items()}
            top = sorted(cards.items(), key=lambda kv: -kv[1])[:6]
            b = f.get("badge")
            x, y = to_tile(f["box"], shape)
            junk = float(p[self.junk].sum())
            if b is not None:
                junk *= 0.3             # scenery wears no badge
            out.append({"x": x, "y": y, "junk": junk, "box": f["box"],
                        "logp": {c: float(np.log(max(v, 1e-4))) for c, v in top},
                        "badge": b["team"] if b else 0, "level": b["level"] if b else None,
                        "hp": b["hp"] if b else 1.0})
        return out
