"""Batch inference driven by a local module whose factory loads the frozen models."""
import argparse
import importlib
import json
from pathlib import Path
import re
import sys
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jev_mc.pipeline import predict


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("manifest", type=Path, help="JSONL, one expression per line")
    args.add_argument("images", type=Path)
    args.add_argument("output", type=Path)
    args.add_argument("--backend", required=True, help="Trusted installed module with a build() factory")
    opt = args.parse_args()
    root = opt.images.resolve(strict=True)
    rows = [json.loads(line) for line in opt.manifest.read_text("utf-8-sig").splitlines()]
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs")
    paths = []
    for row in rows:
        if not re.fullmatch("[A-Za-z0-9_-]+", row["sample_id"]):
            raise ValueError("Invalid sample ID")
        path = (root / row["file_name"]).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("Image outside dataset")
        paths.append(path)
    opt.output.mkdir(parents=True, exist_ok=False)
    backend = importlib.import_module(opt.backend).build()
    for row, path in zip(rows, paths):
        sid = row["sample_id"]
        with Image.open(path) as image:
            mask, _ = predict(image, sid, row["expression"], **backend)
        with (opt.output / (sid + ".png")).open("xb") as f:
            mask.save(f, format="PNG")


if __name__ == "__main__":
    main()
