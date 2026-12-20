"""Prepare two local manifests from the official RRSIS-D annotations."""
import argparse
import csv
import json
import pickle
from pathlib import Path


class RecordsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError("Expected plain annotation records")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refs", type=Path, help="Official refs(unc).p file")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = Path(__file__).resolve().parents[1] / "data"
    with args.refs.open("rb") as f:
        refs = {int(r["ref_id"]): r for r in RecordsOnly(f, encoding="latin1").load()
                if r["split"] == "test"}
    with (data / "rrsisd_index.csv").open(encoding="utf8") as f:
        index = list(csv.DictReader(f))
    pairs = dict()
    for line in (data / "rrsisd_rewrites.jsonl").read_text("utf8").splitlines():
        r = json.loads(line)
        pairs[r["sample_id"]] = r["rewritten"]
    outputs = {"original": [], "rewritten": []}
    for row in index:
        ref = refs[int(row["ref_id"])]
        if any(int(row[k]) != int(ref[k]) for k in ("image_id", "ann_id")):
            raise ValueError("Annotation ID mismatch")
        sentence, = [s for s in ref["sentences"] if int(s["sent_id"]) == int(row["sent_id"])]
        original = sentence.get("raw") or sentence["sent"]
        sid = row["sample_id"]
        for key, value in [("original", original), ("rewritten", pairs[sid])]:
            outputs[key].append(dict(sample_id=sid, file_name=row["file_name"], expression=value))
    args.output.mkdir(exist_ok=False, parents=True)
    for name, rows in outputs.items():
        with (args.output / (name+".jsonl")).open("x", encoding="utf8") as f:
            for record in rows:
                print(json.dumps(record, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
