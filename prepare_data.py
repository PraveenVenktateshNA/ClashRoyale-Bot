r"""Build a 12-class YOLO dataset from the public Clash Royale corpus.

We are not labelling anything ourselves. SudhishNeel/clash-royale-detection
ships 105,000 synthetic arena frames with boxes -- real arena backdrops with
real unit cut-outs pasted at their true in-game scale -- and those ARE
distributed, unlike the real-footage frames, which are labels only and would
need the source YouTube videos rebuilt locally.

WHY RESTRICT TO 12 CLASSES. The pretrained detector carries 174. At 0-400
trophies the opponent owns exactly what we own, so 162 of those classes are
noise that can only produce wrong answers -- on a real frame it called an
Arena 1 unit `electro-giant`. Filtering the model's OUTPUT does not fix that:
it deletes the detection instead of correcting it, turning a wrong name into
a blind spot. Restricting what the model can predict in the first place does
fix it, and a 12-way problem is easier than a 174-way one, so recall should
improve too.

Images are already 568x896 arena crops, which is what the detector expects,
so no cropping decisions are made here.
"""

import io
import pathlib
import shutil

import numpy as np

from cards import BY_NAME, CARDS

# Their class name for each of our cards, and the dataset's own class order.
from detect import CLASS_OF

REPO = "SudhishNeel/clash-royale-detection"
SHARDS = 8
OUT = pathlib.Path(__file__).parent / "data" / "yolo12"
VAL_FRACTION = 0.1


def dataset_classes(path="models/classes.txt"):
    return [l.strip() for l in open(path) if l.strip()]


def id_map(path="models/classes.txt"):
    """-> {their class id: our 0..11 id}. Our ids are the card ids, so the
    trained model's outputs map straight onto cards.py without a lookup."""
    names = dataset_classes(path)
    out = {}
    for our_name, their_name in CLASS_OF.items():
        if their_name not in names:
            raise KeyError(f"{their_name} missing from {path}")
        out[names.index(their_name)] = BY_NAME[our_name].id
    return out


def convert(shards=1, out=OUT, val_fraction=VAL_FRACTION, limit=None,
            require_ours=True, seed=0):
    """Parquet -> YOLO directories. Returns per-class box counts.

    `require_ours` drops frames with none of our cards in them: a frame of
    nothing but Hog Riders teaches a 12-class detector only that the image is
    empty, and empty frames at scale push it toward predicting nothing.
    """
    from PIL import Image
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    out = pathlib.Path(out)
    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)

    m = id_map()
    rng = np.random.default_rng(seed)
    counts = {c.id: 0 for c in CARDS}
    kept = dropped = 0

    for s in range(shards):
        p = hf_hub_download(REPO, f"synthetic_arena/train-{s:05d}-of-{SHARDS:05d}.parquet",
                            repo_type="dataset", local_dir="data")
        for batch in pq.ParquetFile(p).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                objs = row["objects"]
                rows = []
                for bbox, cat in zip(objs["bbox"], objs["category"]):
                    if cat not in m:
                        continue
                    x0, y0, x1, y1 = [float(v) for v in bbox]
                    w, h = 568.0, 896.0
                    cx, cy = (x0 + x1) / 2 / w, (y0 + y1) / 2 / h
                    bw, bh = (x1 - x0) / w, (y1 - y0) / h
                    if bw <= 0 or bh <= 0:
                        continue
                    rows.append(f"{m[cat]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
                    counts[m[cat]] += 1
                if require_ours and not rows:
                    dropped += 1
                    continue
                split = "val" if rng.random() < val_fraction else "train"
                name = row["image_id"]
                img = Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB")
                img.save(out / "images" / split / f"{name}.jpg", quality=90)
                (out / "labels" / split / f"{name}.txt").write_text("\n".join(rows))
                kept += 1
                if limit and kept >= limit:
                    break
            if limit and kept >= limit:
                break
        if limit and kept >= limit:
            break

    names = {c.id: c.name for c in sorted(CARDS, key=lambda c: c.id)}
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\n"
        f"nc: {len(names)}\nnames:\n" +
        "".join(f"  {i}: {n}\n" for i, n in names.items()))
    return {"kept": kept, "dropped": dropped, "counts": counts}


if __name__ == "__main__":
    import argparse
    from cards import BY_ID
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    r = convert(shards=a.shards, limit=a.limit)
    print(f"\nkept {r['kept']} frames, dropped {r['dropped']} "
          f"(none of our cards)\n")
    print(f"{'card':16s} {'boxes':>7s}")
    for cid, n in sorted(r["counts"].items(), key=lambda kv: -kv[1]):
        flag = "   <-- NO DATA" if n == 0 else ""
        print(f"{BY_ID[cid].name:16s} {n:7d}{flag}")
    print(f"\nwrote {OUT}/data.yaml")
