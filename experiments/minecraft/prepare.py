"""Prepare labelled datasets and preserve image lineage across splits."""
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent
GAMES = [
    "Among Us", "Apex Legends", "Fortnite", "Forza Horizon", "Free Fire",
    "Genshin Impact", "God of War", "Minecraft", "Roblox", "Terraria",
]


def visual_hash(image):
    small = np.asarray(image.convert("L").resize((9, 8)), dtype=np.int16)
    return int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")


def game_groups(rows):
    """Join visually near-identical frames, regardless of row or class."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Five disjoint hash bands guarantee a shared band at distance <= 4.
    buckets = {}
    for i, row in enumerate(rows):
        value = row["hash"]
        candidates = set()
        for band, width in enumerate((13, 13, 13, 13, 12)):
            key = band, (value >> (band * 13)) & ((1 << width) - 1)
            members = buckets.setdefault(key, [])
            candidates.update(members)
            members.append(i)
        for j in candidates:
            if (value ^ rows[j]["hash"]).bit_count() <= 4:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(rows))]


def gameplay(source, dest):
    paths = sorted(source.glob("*.parquet"))
    assert len(paths) == 4, "Need all four gameplay shards"
    rows = []
    known = set()
    for shard in paths:
        table = pq.ParquetFile(shard)
        for batch in table.iter_batches(batch_size=32, columns=["image", "label"]):
            for item in batch.to_pylist():
                blob = item["image"]["bytes"]
                digest = hashlib.sha256(blob).hexdigest()
                if digest in known:
                    continue
                known.add(digest)
                label = int(item["label"])
                with Image.open(io.BytesIO(blob)) as image:
                    row = {
                        "label": GAMES[label], "hash": visual_hash(image),
                        "size": list(image.size), "source": item["image"]["path"],
                        "id": digest,
                    }
                    file = dest / "images" / f"{digest}.jpg"
                    if not file.exists():
                        image.convert("RGB").save(file, quality=93)
                    row["path"] = file.relative_to(dest).as_posix()
                    rows.append(row)
    groups = np.asarray(game_groups(rows))
    labels = np.array([GAMES.index(row["label"]) for row in rows])
    total = np.bincount(labels, minlength=len(GAMES))
    best = None
    # Choose the partition based on class counts only, before training.
    for train, rest in GroupShuffleSplit(100, train_size=0.70, random_state=42).split(labels, groups=groups):
        for val, test in GroupShuffleSplit(5, train_size=0.5, random_state=43).split(rest, groups=groups[rest]):
            splits = [train, rest[val], rest[test]]
            counts = np.stack([np.bincount(labels[s], minlength=len(GAMES)) for s in splits])
            score = np.square(counts / total - np.array([[0.70], [0.15], [0.15]])).sum()
            if best is None or score < best[0]:
                best = score, splits
    for split, indices in zip(("train", "validation", "test"), best[1]):
        for i in indices:
            rows[i].update(split=split, group=int(groups[i]))
    return rows


def minecraft(source, dest, masked=False):
    rows = []
    for shard in sorted(source.glob("*.parquet")):
        split = shard.name.split("-")[0]
        split = "validation" if split == "valid" else split
        print("Reading", shard.name, flush=True)
        columns = ["image", "image_id", "objects", "spot_id", "dimension"]
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16, columns=columns):
            for item in batch.to_pylist():
                candidates = {}
                with Image.open(io.BytesIO(item["image"]["bytes"])) as image:
                    for obj in item["objects"]:
                        if obj.get("iscrowd"):
                            continue
                        x, y, w, h = obj["bbox"]
                        if min(w, h) < 32:
                            continue
                        name = str(obj["category"])
                        if name not in candidates or w * h > candidates[name][0]:
                            candidates[name] = (w * h, x, y, w, h, obj["segmentation"])
                    for label, (_, x, y, w, h, segmentation) in sorted(candidates.items()):
                        bounds = (
                            max(0, int(x - .08*w)), max(0, int(y - .08*h)),
                            min(image.width, int(x + 1.08*w)),
                            min(image.height, int(y + 1.08*h)),
                        )
                        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
                            continue
                        crop = image.crop(bounds).convert("RGB")
                        if masked:
                            from pycocotools import mask as coco
                            encoded = dict(segmentation)
                            if isinstance(encoded["counts"], str):
                                encoded["counts"] = encoded["counts"].encode("ascii")
                            left, top, right, bottom = bounds
                            mask = coco.decode(encoded)[top:bottom, left:right].astype(bool)
                            pixels = np.asarray(crop).copy()
                            pixels[~mask] = 127
                            crop = Image.fromarray(pixels)
                        identity = f"{shard.stem}_{item['image_id']}_{len(rows)}"
                        file = dest / "images" / f"{identity}.jpg"
                        crop.save(file, quality=93)
                        rows.append({
                            "id": identity, "label": label, "split": split,
                            "group": f"{item['dimension']}:{item['spot_id']}",
                            "source": item["image_id"], "size": list(image.size),
                            "crop_size": list(crop.size),
                            "path": file.relative_to(dest).as_posix(),
                            "digest": hashlib.sha256(crop.tobytes()).hexdigest(),
                        })
    counts = Counter((r["split"], r["label"]) for r in rows)
    classes = [name for name in sorted({r["label"] for r in rows})
               if counts["train", name] >= 80 and counts["validation", name] >= 15]
    print("Candidate classes:", classes, flush=True)
    print("Crop counts:", dict(counts), flush=True)
    # Class selection never uses test examples or test accuracy.
    allowed = [row for row in rows if row["label"] in classes]
    seen = set()
    result = []
    for split in ("test", "validation", "train"):
        for row in allowed:
            if row["split"] == split and row["digest"] not in seen:
                seen.add(row["digest"])
                result.append(row)
    return result


def prepare(kind):
    source = ROOT / "data" / ("minecraft" if kind == "minecraft_masked" else kind)
    dest = ROOT / "prepared" / kind
    (dest / "images").mkdir(parents=True, exist_ok=True)
    rows = gameplay(source, dest) if kind == "gameplay" else minecraft(
        source, dest, masked=kind == "minecraft_masked",
    )
    assert len(rows) >= 1000, f"Only {len(rows)} usable images"
    groups = {}
    for row in rows:
        assert groups.setdefault(row["group"], row["split"]) == row["split"]
    report = {
        "rows": len(rows),
        "classes": sorted({row["label"] for row in rows}),
        "source_resolutions": sorted({tuple(row["size"]) for row in rows}),
        "counts": {s: dict(Counter(r["label"] for r in rows if r["split"] == s))
                   for s in ("train", "validation", "test")},
    }
    assert len(report["classes"]) >= 3 and all(report["counts"].values()), report
    (dest / "manifest.json").write_text(json.dumps(rows), encoding="utf-8")
    (dest / "data_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["gameplay", "minecraft", "minecraft_masked"])
    prepare(parser.parse_args().kind)
