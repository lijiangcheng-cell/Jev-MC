"""Join a locally obtained JSONL of original expressions to the release by sample_id."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("originals", type=Path, help="JSONL with sample_id and expression")
parser.add_argument("output", type=Path)
args = parser.parse_args()
folder = Path(__file__).resolve().parents[1] / "data"
pairs = [json.loads(s) for s in (folder/"rrsisd_rewrites.jsonl").read_text("utf8").splitlines()]
records = [json.loads(s) for s in args.originals.read_text("utf-8-sig").splitlines()]
originals = {r["sample_id"]: r["expression"] for r in records}
if len(originals) != len(records) or originals.keys() != {p["sample_id"] for p in pairs}:
    parser.error("Provide exactly one original per released sample ID")
with args.output.open("x", encoding="utf8") as f:
    for p in pairs:
        print(json.dumps(dict(p, original=originals[p["sample_id"]]), ensure_ascii=False), file=f)
