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


# --------------------------------------------------------------------------
# Step 1: our own units, named by the play log and followed by tracking.
#
# The log says WHAT we played, WHERE and WHEN, so the unit that appears on
# that tile a moment later is labelled without guessing. From there each
# unit is followed frame to frame through the class-agnostic proposals.
# Colour cannot do this job: a blue-vs-red pixel rule gets the team right on
# only 85% of hand-labelled units (Mini P.E.K.K.A wears blue on both sides).

SPAWN_WINDOW = (0.25, 2.5)   # s after the play during which the unit appears
SPAWN_RADIUS = 70            # px in the 568x896 crop
GATE_BASE = 20               # px slack on top of movement
GATE_PER_S = 40              # px per second (~1.3 tiles/s); swept 40/60/90 on match 7
LOST_AFTER = 1.0             # s without a match -> the unit is gone. Kept short:
                             # a dead unit's track otherwise jumps to whatever
                             # stands nearby (on match 7, our Musketeer's track
                             # took over the enemy Mini P.E.K.K.A for 9 frames)
# Box size per card in the crop, measured on match 7's hand labels (min, max
# of w and h), widened 25%. Stops Minions spawning over a Giant from taking
# the Giant's box.
SIZE = {"Knight": ((44, 60), (80, 80)), "Giant": ((80, 87), (112, 110)),
        "Musketeer": ((37, 49), (66, 82)), "Minions": ((25, 44), (63, 72)),
        "Mini P.E.K.K.A": ((33, 42), (75, 72)), "Archers": ((26, 40), (48, 63))}
SIZE_SLACK = 1.25
EMIT_AFTER = 1.0             # s after the play: before this the spot shows the
                             # card's name banner, not the unit (measured: still
                             # the banner at 0.83s, units spawning by 1.3s)
BANNER_RADIUS = 45           # px around a fresh play where NO track may label,
                             # so an older track cannot jump onto the banner
RED_VETO = 0.12              # red-minus-blue pixel share that marks an enemy


def tile_to_crop(tile, frame_shape, layout=None):
    """Arena tile -> pixel centre in the 568x896 model crop."""
    from capture import LAYOUT
    layout = layout or LAYOUT
    h, w = frame_shape[:2]
    px, py = layout.tile_px(tile[0], tile[1], w, h)
    x0, y0, x1, y1 = detect.arena_box(frame_shape)
    W, H = detect.MODEL_INPUT
    return (px - x0) * W / (x1 - x0), (py - y0) * H / (y1 - y0)


def match_proposals(session, n, model=None, cache=True):
    """-> [(file, wall, [(box, name, conf)])] for every match frame, cached."""
    from PIL import Image
    session = pathlib.Path(session)
    path = session / "labels" / f"props_match_{n:02d}.json"
    if cache and path.exists():
        return [tuple(x) for x in json.loads(path.read_text())]
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    start = next(e["wall"] for e in ev if e["kind"] == "match_start" and e["n"] == n)
    end = next(e["wall"] for e in ev if e["kind"] == "match_end" and e["n"] == n)
    out = []
    for e in ev:
        if e["kind"] == "frame" and start <= e["wall"] <= end and e.get("screen") == "match":
            crop = model_crop(np.asarray(Image.open(session / e["file"]).convert("RGB")))
            out.append((e["file"], e["wall"], proposals(crop, model=model)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def fits(cls, b):
    if cls not in SIZE:
        return True
    (wl, hl), (wh, hh) = SIZE[cls]
    w, h = b[2] - b[0], b[3] - b[1]
    return wl / SIZE_SLACK <= w <= wh * SIZE_SLACK and hl / SIZE_SLACK <= h <= hh * SIZE_SLACK


# A card's name banner ("Mini P.E.K.K.A lvl 4") is big white outlined text
# over the spawn spot, and can outlast EMIT_AFTER when the tap lands late.
# Share of pure-white pixels in the box widened 30px and raised 45px:
# match 7's 158 hand-labelled units peak at 0.027, banner boxes start at 0.063.
BANNER_WHITE = 0.045


def whiteness(crop, b):
    x0, y0, x1, y1 = [int(v) for v in b]
    c = crop[max(0, y0 - 45):y1, max(0, x0 - 30):x1 + 30]
    return float((c > 235).all(-1).mean()) if c.size else 0.0


# The Giant's bare pink skin reads as red (32% on match 7) on our side too,
# so the red veto would delete every Giant we play.
NO_RED_VETO = {"Giant"}


def team_ok(cls, red):
    return cls in NO_RED_VETO or red < RED_VETO


def redness(crop, b):
    """Share of red pixels minus share of blue ones: enemy units are drawn red."""
    x0, y0, x1, y1 = [int(v) for v in b]
    c = crop[max(0, y0):y1, max(0, x0):x1].reshape(-1, 3).astype(int)
    if not len(c):
        return 0.0
    r, g, bl = c[:, 0], c[:, 1], c[:, 2]
    return float(((r > bl + 40) & (r > g + 40)).mean() - ((bl > r + 40) & (bl > g + 10)).mean())


def track_own(session, n, frame_shape=(1206, 540, 3), model=None):
    """-> {file: [{"box", "cls", "team": 1, "shared": bool}]} for our units.

    `shared` marks a box claimed by two of our tracks (e.g. two Minions the
    detector merged into one box): such a label is not one unit and must be
    split or dropped before training."""
    from cards import BY_NAME
    session = pathlib.Path(session)
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    start = next(e["wall"] for e in ev if e["kind"] == "match_start" and e["n"] == n)
    end = next(e["wall"] for e in ev if e["kind"] == "match_end" and e["n"] == n)
    plays = [e for e in ev if e["kind"] == "play" and start <= e["wall"] <= end
             and not e.get("dry_run") and e["card"] in UNIT_NAMES]
    frames = match_proposals(session, n, model=model)

    pending = [dict(cls=p["card"], count=BY_NAME[p["card"]].count, wall=p["wall"],
                    at=tile_to_crop(p["tile"], frame_shape)) for p in plays]
    plays_at = list(pending)
    tracks, out, last_wall = [], {}, None
    from PIL import Image
    for f, wall, props in frames:
        last_wall = wall
        crop = model_crop(np.asarray(Image.open(session / f).convert("RGB")))
        red = [redness(crop, b) for b, _, _ in props]
        claimed = {}                                   # proposal idx -> [track]
        # 1. continue live tracks: greedy nearest-first over all pairs
        pairs = []
        for ti, t in enumerate(tracks):
            gate = GATE_BASE + GATE_PER_S * (wall - t["seen"])
            for pi, (b, _, _) in enumerate(props):
                if not team_ok(t["cls"], red[pi]) or not fits(t["cls"], b):
                    continue
                c = _centre(b)
                d = ((c[0] - t["pos"][0]) ** 2 + (c[1] - t["pos"][1]) ** 2) ** 0.5
                if d <= gate:
                    pairs.append((d, ti, pi))
        done = set()
        for d, ti, pi in sorted(pairs):
            if ti in done:
                continue
            # a proposal may hold several units only of the SAME deploy group
            owners = claimed.get(pi, [])
            if owners and any(tracks[o]["group"] != tracks[ti]["group"] for o in owners):
                continue
            done.add(ti)
            claimed.setdefault(pi, []).append(ti)
            tracks[ti]["pos"] = _centre(props[pi][0])
            tracks[ti]["seen"] = wall
        # 2. seed new deploys
        for p in list(pending):
            age = wall - p["wall"]
            if age > SPAWN_WINDOW[1]:
                pending.remove(p)
                continue
            if age < SPAWN_WINDOW[0]:
                continue
            near = sorted(
                (((_centre(b)[0] - p["at"][0]) ** 2 + (_centre(b)[1] - p["at"][1]) ** 2) ** 0.5, pi)
                for pi, (b, _, _) in enumerate(props)
                if pi not in claimed and team_ok(p["cls"], red[pi]) and fits(p["cls"], b))
            near = [pi for d, pi in near if d <= SPAWN_RADIUS]
            if not near:
                continue
            pending.remove(p)
            group = id(p)
            for k in range(p["count"]):
                pi = near[min(k, len(near) - 1)]       # fewer boxes than units -> share
                tracks.append(dict(cls=p["cls"], group=group, pos=_centre(props[pi][0]),
                                   seen=wall, born=p["wall"]))
                claimed.setdefault(pi, []).append(len(tracks) - 1)
        # 3. emit, then retire lost tracks
        labs = []
        banners = [p["at"] for p in plays_at if 0 <= wall - p["wall"] < EMIT_AFTER]
        for pi, owners in claimed.items():
            if wall - tracks[owners[0]]["born"] < EMIT_AFTER:
                continue
            c = _centre(props[pi][0])
            if any(((c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2) ** 0.5 < BANNER_RADIUS
                   for a in banners):
                continue
            if whiteness(crop, props[pi][0]) > BANNER_WHITE:
                # a banner, not a unit -- and a frame with a banner in it is
                # ambiguous, so mark it for exclusion rather than label it
                labs.append({"box": props[pi][0], "cls": None, "banner": True})
                continue
            labs.append({"box": props[pi][0], "cls": tracks[owners[0]]["cls"],
                         "team": 1, "shared": len(owners) > 1})
        out[f] = labs
        tracks = [t for t in tracks if wall - t["seen"] <= LOST_AFTER]
        # re-index claimed is not needed past this frame
    return out


def score_own(auto, labels, thr=0.5):
    """Our-team auto labels against hand labels on the frames both cover.
    -> (right, wrong, missed): right = same box+class as a hand label of ours;
    wrong = an auto box with no such match (enemy unit, wrong class, nothing)."""
    right = wrong = missed = 0
    for f, gt in labels.items():
        ours = [g for g in gt if g["team"] == 1]
        used = set()
        for a in auto.get(f, []):
            hit = next((i for i, g in enumerate(ours) if i not in used
                        and g["cls"] == a["cls"] and iou(a["box"], g["box"]) >= thr), None)
            if hit is None:
                wrong += 1
            else:
                used.add(hit)
                right += 1
        missed += len(ours) - len(used)
    return right, wrong, missed
