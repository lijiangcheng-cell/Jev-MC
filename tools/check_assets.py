"""Validate the local RISBench archives against the release inventory."""
import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
data = Path(__file__).resolve().parents[1] / "data"
with (data/"risbench_parts.csv").open(encoding="utf8") as stream:
    rows = list(csv.DictReader(stream))
expected = {json.loads(line)["file_name"] for line in
            (data/"risbench_test.jsonl").read_text(encoding="utf8").splitlines()}
seen = set()
for row in rows:
    path = args.directory/row["filename"]
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != row["sha256"] or path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"Checksum mismatch for {path.name}")
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        images = {n[8:] for n in names if n.startswith("img_rgb/")}
        if (names != {k + "/" + x for x in images for k in ("img_rgb", "mask")}
                or len(images) != int(row["unique_images"]) or images & seen
                or len(names) != len(z.infolist())):
            raise ValueError(f"Incomplete or duplicated pair in {path.name}")
        seen.update(images)
if seen != expected:
    raise ValueError("Files do not match test manifest")
print(f"Verified {len(rows)} archives with {len(seen)} unique image/mask pairs")
