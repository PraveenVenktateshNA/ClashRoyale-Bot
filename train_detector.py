r"""Fine-tune the Clash Royale detector down to our Arena 1 cards.

Starts from SudhishNeel's pretrained YOLOv8 rather than from scratch: its
backbone already knows what Clash Royale units look like, so this is a few
epochs rather than a few days, and we label nothing ourselves.

WHAT THE PUBLIC DATA ACTUALLY COVERS. Measured, not assumed -- see the counts
`prepare_data.py` prints. The 105k synthetic frames were generated for the
RARE cards, because real footage already covers the commons; our deck is all
commons, so synthetic covers only 8 of our 12. The real-footage labels come
from top-ladder YouTube, where an Arena 1 deck is the opposite of meta:
across 14 graded videos, Archers appear 0 times and Fireball 0.

    well covered   spear-goblin 1754, goblin-hut 1413, goblin 991,
                   knight 685, minion 502, archer 282 (synthetic)
    thin           giant, goblin-cage
    absent         musketeer 16, mini-pekka 34, arrows 4, fireball 0

SPELLS ARE NOT UNITS, so Arrows and Fireball are excluded rather than chased.
They are transient effects that occupy no tile: we know our own casts, and
the opponent's are inferred from their elixir, which `OpponentModel` already
computes. That leaves Musketeer and Mini P.E.K.K.A as the only real gaps, and
those are what `record.py` auto-labels while a human plays normally.

So this trains on what exists now, and the two gaps get filled from our own
recordings -- which we want regardless, because this phone renders the arena
differently from a YouTube broadcast.
"""

import pathlib

from cards import BY_NAME

WEIGHTS = pathlib.Path(__file__).parent / "models" / "cr_yolov8_v8.pt"
DATA = pathlib.Path(__file__).parent / "data" / "yolo12" / "data.yaml"
OUT = pathlib.Path(__file__).parent / "models" / "finetune"

# Transient effects, not occupants of a tile. Excluded from detection.
SPELLS = ("Arrows", "Fireball")
SPELL_IDS = {BY_NAME[n].id for n in SPELLS}


def train(epochs=12, imgsz=800, batch=8, device="mps", data=DATA,
          weights=WEIGHTS, out=OUT, name="arena1"):
    """Fine-tune and return the ultralytics results object.

    imgsz 800 matches what the base model was trained at; changing it throws
    away the thing we are starting from.
    """
    from ultralytics import YOLO
    m = YOLO(str(weights))
    return m.train(data=str(data), epochs=epochs, imgsz=imgsz, batch=batch,
                   device=device, project=str(out), name=name, exist_ok=True,
                   pretrained=True, verbose=True)


def evaluate(weights, data=DATA, device="mps", imgsz=800):
    from ultralytics import YOLO
    return YOLO(str(weights)).val(data=str(data), device=device, imgsz=imgsz)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--eval", help="weights to evaluate instead of training")
    a = ap.parse_args()

    if a.eval:
        r = evaluate(a.eval, device=a.device)
        print(f"mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}")
    else:
        if not DATA.exists():
            raise SystemExit(f"{DATA} missing -- run prepare_data.py first")
        r = train(epochs=a.epochs, batch=a.batch, device=a.device)
        print(f"\nbest weights: {OUT}/arena1/weights/best.pt")
