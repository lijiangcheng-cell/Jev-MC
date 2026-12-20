"""Offline checks for recorded scores, plus evaluation of user-supplied masks."""
import argparse
import csv
import json
from collections import Counter
from math import fsum, isclose
from pathlib import Path

from .selection import pair_options, positive_points, select

DATA = Path(__file__).resolve().parents[1] / "data"


def load_rows(name):
    with (DATA / name).open(encoding="utf8", newline="") as f:
        reader = csv.DictReader(f) if name.endswith(".csv") else map(json.loads, f)
        result = {}
        for row in reader:
            sid = row["sample_id"]
            if sid in result:
                raise ValueError("Duplicate sample ID")
            result[sid] = row
    return result


def metrics(pixels):
    values = list(pixels)
    if not values or any(not 0 <= i <= u <= 480**2 for i, u in values):
        raise ValueError("Invalid intersection or union")
    return (100 * fsum(i / max(1, u) for i, u in values) / len(values),
            100 * sum(i for i, _ in values) / max(1, sum(u for _, u in values)))


def count_pixels(prediction, truth):
    import numpy as np
    from PIL import Image

    def grid(img):
        if img.mode not in ("1", "L", "P", "I", "I;16"):
            raise ValueError("Single-channel binary mask required")
        binary = Image.fromarray(np.asarray(img) > 0)
        return np.asarray(binary.resize((480, 480), Image.Resampling.NEAREST))
    p, g = grid(prediction), grid(truth)
    return int((p & g).sum()), int((p | g).sum())


def score_masks(dataset, predictions, truth):
    """One prediction per expression. Never join predictions by scene alone."""
    from PIL import Image
    index = load_rows("risbench_test.jsonl" if dataset == "risbench" else "rrsisd_index.csv")
    for sid, row in index.items():
        gt = row["file_name"] if dataset == "risbench" else sid + ".png"
        with Image.open(predictions / (sid + ".png")) as p, Image.open(truth / gt) as g:
            yield count_pixels(p, g)


def replay():
    rows = load_rows("rrsisd_scores.csv")
    traces = load_rows("rrsisd_selection.jsonl")
    rewrites = load_rows("rrsisd_rewrites.jsonl")
    assert len(rows) == 3481 and rows.keys() == traces.keys() == rewrites.keys()
    assert rows.keys() == load_rows("rrsisd_index.csv").keys()
    counts = Counter(t["family"] for t in rewrites.values())
    assert len(counts) == 9
    print("Rewrite types", dict(sorted(counts.items())))
    calls = Counter()
    for sid, rec in traces.items():
        n = len(rec["boxes"])
        assert n == len(rec["evidence"])
        pair = rec["shortlist"]

        def recorded(stage, ids):
            calls[stage] += 1
            if stage == "global":
                k = pair_options(n).index(tuple(sorted(pair)))
            else:
                k = pair.index(rec["selected"])
            return f"{k+1:02}"

        ids, selected = select(sid, n, recorded)
        assert ids == pair and selected == rec["selected"], sid
        if selected:
            positive_points(rec["boxes"][selected-1], rec["point"])
    assert calls == {"global": 1310, "local": 2211}
    print("Recorded choices", dict(calls))
    for side, goal in [("original", (61.09, 66.80)), ("rewrite", (59.41, 65.70))]:
        miou, oiou = metrics((int(r[side+"_intersection"]), int(r[side+"_union"]))
                             for r in rows.values())
        assert (round(miou, 2), round(oiou, 2)) == goal
        print(f"RRSIS-D {side}  n={len(rows)}  mIoU={miou:.4f}  oIoU={oiou:.4f}")
    ris = load_rows("risbench_scores.csv")
    assert len(ris) == 16159 and ris.keys() == load_rows("risbench_test.jsonl").keys()
    totals = json.loads((DATA / "risbench_summary.json").read_text(encoding="utf8"))
    miou = 100 * fsum(float(r["iou"]) for r in ris.values()) / len(ris)
    oiou = 100 * totals["intersection"] / totals["union"]
    available = [r for r in ris.values() if r["intersection"] and r["union"]]
    for r in available:
        assert isclose(int(r["intersection"])/max(1, int(r["union"])), float(r["iou"]), abs_tol=1e-12)
    assert (round(miou, 2), round(oiou, 2)) == (59.07, 62.11)
    print(f"RISBench  n={len(ris)}  mIoU={miou:.4f}  oIoU={oiou:.4f} (archived totals)")
    print(f"Fresh pixel counts verified for {len(available)} of {len(ris)} predictions.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["rrsisd", "risbench"])
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        if not __debug__:
            parser.error("Use normal Python mode with assertions enabled")
        replay()
    elif not all(vars(args).values()):
        parser.error("Set dataset, predictions and truth together")
    else:
        print("mIoU and oIoU (%)", metrics(score_masks(args.dataset, args.predictions, args.truth)))


if __name__ == "__main__":
    main()
