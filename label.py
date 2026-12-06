r"""Hand-label our own recordings for the detector.

The pretrained detector FINDS units on phone frames reasonably well but NAMES
them badly (our Knight came back as `electro-wizard`). So proposals come from
it, class-agnostic and at a low threshold, and every name is decided by a
person (or, for our own deploys, by the play log).

Everything works in the detector's own input space: the arena crop from
`detect.arena_box`, resized to `detect.MODEL_INPUT` (568x896). Labels are
saved there too, so they drop straight into the YOLO dataset.

Label file, one per session: labels/<match>.json
    {"frames/01234.jpg": [{"box": [x0, y0, x1, y1], "cls": "Knight",
                           "team": 1}, ...], ...}
A frame present with [] means "checked, no units". A frame absent means
"not checked" -- never confuse the two, or empty frames teach the model to
miss things.
"""

import json
import pathlib

import numpy as np

import detect
from cards import CARDS

UNIT_NAMES = [c.name for c in CARDS if c.name not in ("Arrows", "Fireball")]
PROPOSAL_CONF = 0.05
NMS_IOU = 0.5


def match_frames(session, n, every=1.0):
    """-> frame files of match n, one per `every` seconds of wall clock."""
    session = pathlib.Path(session)
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    start = next(e["wall"] for e in ev if e["kind"] == "match_start" and e["n"] == n)
    end = next(e["wall"] for e in ev if e["kind"] == "match_end" and e["n"] == n)
    out, last = [], -1e9
    for e in ev:
        if e["kind"] == "frame" and start <= e["wall"] <= end \
                and e.get("screen") == "match" and e["wall"] - last >= every - 1e-6:
            out.append(e["file"])
            last = e["wall"]
    return out


def model_crop(img):
    """Full phone frame -> the 568x896 arena crop the detector sees."""
    from PIL import Image
    x0, y0, x1, y1 = detect.arena_box(img.shape)
    return np.asarray(Image.fromarray(img[y0:y1, x0:x1]).resize(detect.MODEL_INPUT))


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def proposals(crop, conf=PROPOSAL_CONF, model=None):
    """-> [(box, name, conf)] class-agnostic: overlapping boxes of different
    classes are one unit, so keep only the most confident of each cluster."""
    m = model or detect.load()
    r = m.predict(crop, imgsz=800, conf=conf, verbose=False)[0]
    cands = []
    for b, c, p in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
        name = m.names[int(c)]
        if name in detect.NOT_UNITS:
            continue
        cands.append(([round(float(v)) for v in b], name, float(p)))
    cands.sort(key=lambda x: -x[2])
    keep = []
    for c in cands:
        if all(iou(c[0], k[0]) < NMS_IOU for k in keep):
            keep.append(c)
    return keep


def render(crop, props, title=""):
    """Crop with a 50px coordinate grid and numbered proposal boxes."""
    from PIL import Image, ImageDraw
    im = Image.fromarray(crop).convert("RGB")
    d = ImageDraw.Draw(im, "RGBA")
    W, H = im.size
    for x in range(0, W, 50):
        d.line([(x, 0), (x, H)], fill=(255, 255, 255, 60))
        d.text((x + 2, 2), str(x), fill=(255, 255, 255, 200))
    for y in range(0, H, 50):
        d.line([(0, y), (W, y)], fill=(255, 255, 255, 60))
        d.text((2, y + 2), str(y), fill=(255, 255, 255, 200))
    for i, (b, name, p) in enumerate(props):
        d.rectangle(b, outline=(255, 0, 0, 255), width=2)
        d.rectangle([b[0], b[1] - 12, b[0] + 22, b[1]], fill=(0, 0, 0, 200))
        d.text((b[0] + 2, b[1] - 12), str(i), fill=(255, 255, 0, 255))
    if title:
        d.rectangle([0, H - 16, W, H], fill=(0, 0, 0, 200))
        d.text((4, H - 14), title, fill=(255, 255, 255, 255))
    return im


def load_labels(path):
    path = pathlib.Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def save_labels(path, labels):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(labels, indent=1, sort_keys=True))


def to_yolo(labels, class_names):
    """{frame: [label]} -> {frame: "cls cx cy w h\n..."} normalised to the crop."""
    W, H = detect.MODEL_INPUT
    out = {}
    for f, items in labels.items():
        lines = []
        for it in items:
            x0, y0, x1, y1 = it["box"]
            lines.append(f"{class_names.index(it['cls'])} {(x0 + x1) / 2 / W:.6f} "
                         f"{(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        out[f] = "\n".join(lines)
    return out


def predict(crop, model, conf=detect.CONF):
    """-> [(box, card_name, conf)] from either vocabulary, units of our 12
    only (anything else is what the live bot drops)."""
    r = model.predict(crop, imgsz=800, conf=conf, verbose=False)[0]
    out = []
    for b, c, p in zip(r.boxes.xyxy, r.boxes.cls, r.boxes.conf):
        name = model.names[int(c)]
        card = detect.CARD_OF.get(name)
        if card is None:
            continue
        from cards import BY_ID
        out.append(([float(v) for v in b], BY_ID[card].name, float(p)))
    return out


def score(preds, labels, thr=0.5):
    """Greedy IoU matching per frame. -> dict of counts:
    tp_box (any class), tp_cls (right class), n_gt, n_pred, per-class recall."""
    import collections
    tp_box = tp_cls = n_gt = n_pred = 0
    per = collections.defaultdict(lambda: [0, 0])          # cls -> [hit, total]
    for f, gt in labels.items():
        pr = sorted(preds.get(f, []), key=lambda x: -x[2])
        n_gt += len(gt)
        n_pred += len(pr)
        used = set()
        for g in gt:
            per[g["cls"]][1] += 1
        for b, name, p in pr:
            best, bi = thr, None
            for i, g in enumerate(gt):
                if i not in used and iou(b, g["box"]) >= best:
                    best, bi = iou(b, g["box"]), i
            if bi is not None:
                used.add(bi)
                tp_box += 1
                if name == gt[bi]["cls"]:
                    tp_cls += 1
                    per[gt[bi]["cls"]][0] += 1
    return {"n_gt": n_gt, "n_pred": n_pred, "tp_box": tp_box, "tp_cls": tp_cls,
            "found": tp_box / max(n_gt, 1), "named": tp_cls / max(n_gt, 1),
            "precision": tp_cls / max(n_pred, 1),
            "per_class": {k: f"{h}/{t}" for k, (h, t) in sorted(per.items())}}
