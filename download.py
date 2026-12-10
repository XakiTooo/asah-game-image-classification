"""Download the documented public dataset shards."""
import argparse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
DATASETS = {
    "gameplay": (
        "Bingsu/Gameplay_Images",
        [
            "train-00000-of-00004-26e1e7b0c2970d15.parquet",
            "train-00001-of-00004-07c2e80764858021.parquet",
            "train-00002-of-00004-5c425d11f843e166.parquet",
            "train-00003-of-00004-608084c187a2de93.parquet",
        ],
    ),
    "minecraft": (
        "OlleOltorp/minecraft-mobs",
        [
            *(f"train-{i:05d}-of-00035.parquet" for i in (0, 1, 8, 9, 16)),
            *(f"{split}-{i:05d}-of-00005.parquet" for split in ("valid", "test") for i in (0, 1)),
        ],
    ),
}


def download(kind):
    repo, names = DATASETS[kind]
    dest = ROOT / "data" / kind
    dest.mkdir(parents=True, exist_ok=True)
    for index, name in enumerate(names):
        path = dest / (f"{index}.parquet" if kind == "gameplay" else name)
        if path.is_file():
            with path.open("rb") as existing:
                if path.stat().st_size > 8:
                    existing.seek(-4, 2)
                    if existing.read() == b"PAR1":
                        continue
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/data/{name}"
        temporary = path.with_suffix(".part")
        print("Downloading", name, flush=True)
        with requests.get(url, timeout=(15, 90), stream=True) as response:
            response.raise_for_status()
            with temporary.open("wb") as file:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    file.write(chunk)
        temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=DATASETS)
    download(parser.parse_args().kind)
