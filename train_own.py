r"""Fine-tune the live detector on our own fully-labelled frames.

    python train_own.py build      # labels/*.json + session frames -> data/own_a1
    python train_own.py train      # fine-tune from models/cr_yolov8_v8.pt
    python train_own.py score W    # score weights W on the held-out match 7

Data: labels/20261202-235752_train_m01-06.json, 178 frames from matches 1-6
where every unit is boxed (step 2). Match 3 is the validation split (whole
match, so near-duplicate neighbouring frames cannot leak across), the other
five train. Match 7 is never seen: it is the test, scored with label.score
exactly like the 30% baseline.

The class list stays the live model's 187 names (a prefix of the permanent
208 in labels/classes.txt), so the detection head keeps its pretrained
weights instead of being rebuilt from scratch.
"""

import json
import pathlib
import shutil
import sys

import numpy as np
from PIL import Image

import detect
import label

ROOT = pathlib.Path(__file__).parent
SESSION = ROOT / "sessions" / "20261202-235752"
LABELS = ROOT / "labels" / "20261202-235752_train_m01-06.json"
TEST = ROOT / "labels" / "20261202-235752_match_07.json"
DATA = ROOT / "data" / "own_a1"
OUT = ROOT / "models" / "finetune"
VAL_MATCH = 3


def class_names():
    return [l.strip() for l in open(ROOT / "models" / "classes.txt") if l.strip()]


def match_of(session=SESSION):
    """frame file -> match number, from the play log."""
    ev = [json.loads(l) for l in open(session / "log.jsonl")]
    starts = sorted((e["wall"], e["n"]) for e in ev if e["kind"] == "match_start")
    out = {}
    for e in ev:
        if e["kind"] == "frame":
            ns = [n for w, n in starts if w <= e["wall"]]
            if ns:
                out[e["file"]] = ns[-1]
    return out


def build(labels=LABELS, out=DATA, val_match=VAL_MATCH):
    names = class_names()
    idx = {n: i for i, n in enumerate(names)}
    frames = json.loads(pathlib.Path(labels).read_text())
    mof = match_of()
    shutil.rmtree(out, ignore_errors=True)
    counts = {"train": 0, "val": 0}
    for f, labs in frames.items():
        split = "val" if mof[f] == val_match else "train"
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        crop = label.model_crop(np.asarray(Image.open(SESSION / f).convert("RGB")))
        stem = pathlib.Path(f).stem
        Image.fromarray(crop).save(out / "images" / split / f"{stem}.jpg", quality=95)
        W, H = detect.MODEL_INPUT
        rows = []
        for l in labs:
            x0, y0, x1, y1 = l["box"]
            rows.append(f"{idx[l['cls']]} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} "
                        f"{(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
        (out / "labels" / split / f"{stem}.txt").write_text("\n".join(rows))
        counts[split] += 1
    yaml = [f"path: {out}", "train: images/train", "val: images/val", f"nc: {len(names)}", "names:"]
    yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
    (out / "data.yaml").write_text("\n".join(yaml) + "\n")
    return counts


def train(name="own_a1", epochs=60, freeze=10, imgsz=800, batch=8, device="mps"):
    """Small data: freeze the backbone, low lr, stop when val stops improving."""
    from ultralytics import YOLO
    m = YOLO(str(detect.BASE_WEIGHTS))   # always from the public base model
    return m.train(data=str(DATA / "data.yaml"), epochs=epochs, imgsz=imgsz, batch=batch,
                   device=device, project=str(OUT), name=name, exist_ok=True,
                   freeze=freeze, lr0=0.002, optimizer="AdamW", patience=20,
                   cos_lr=True, plots=False, verbose=False)


def score(weights, confs=(0.25, 0.10)):
    from ultralytics import YOLO
    m = YOLO(str(weights))
    gt = json.loads(TEST.read_text())
    out = {}
    for conf in confs:
        preds = {}
        for f in gt:
            crop = label.model_crop(np.asarray(Image.open(SESSION / f).convert("RGB")))
            preds[f] = label.predict(crop, m, conf=conf)
        out[conf] = label.score(preds, gt)
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "build":
        print(build())
    elif cmd == "train":
        train(*sys.argv[2:3])
    elif cmd == "score":
        for conf, r in score(sys.argv[2]).items():
            print(f"conf {conf}: named {r['named']:.0%} ({r['tp_cls']}/{r['n_gt']}) "
                  f"found {r['found']:.0%} precision {r['precision']:.0%}  {r['per_class']}")
