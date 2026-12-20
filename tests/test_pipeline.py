import json
import unittest
from pathlib import Path

from PIL import Image

from jev_mc.evaluate import count_pixels, metrics
from jev_mc.pipeline import predict
from jev_mc.pool import detect, duplicate, ranked, retrieve, views
from jev_mc.selection import positive_points, select, window


class PipelineTest(unittest.TestCase):
    def test_paper_example(self):
        path = Path(__file__).resolve().parents[1] / "data/rrsisd_selection.jsonl"
        with path.open(encoding="utf8") as f:
            rec = next(r for r in map(json.loads, f) if r["sample_id"] == "test_ref18303_sent18303")
        self.assertEqual(select(rec["sample_id"], 4, lambda stage, ids:
                                "04" if stage == "global" else "01"), ([3, 2], 3))
        self.assertEqual(window(rec["boxes"][2]), (559, 433, 195))
        self.assertEqual(window(rec["boxes"][1]), (276, 184, 232))
        self.assertEqual(rec["selected"], 3)

    def test_early_returns_and_invalid_reply(self):
        self.assertEqual(select("x", 0, None), ([], None))
        self.assertEqual(select("x", 1, None), ([1], 1))
        with self.assertRaises(ValueError):
            select("x", 2, lambda *args: "03")
        with self.assertRaises(ValueError):
            select("x", 3, lambda *args: "00")

    def test_geometry(self):
        self.assertEqual(len(list(views((800, 800)))), 5)
        self.assertIn((20, 20, 512, 512), list(views((512, 512))))
        b = [0, 0, 10, 10]
        self.assertTrue(duplicate(b, [0, 0, 9, 10]))
        self.assertEqual(positive_points(b, [12, 1]), [[5, 5]])
        self.assertEqual(positive_points(b, [5, 5]), [[5, 5]])
        self.assertEqual(positive_points(b, [0, 1]), [[0, 1], [5, 5]])
        boxes, ev = ranked([(.9, b, "ship"), (.7, b, "blue ship")], "LAE")
        self.assertEqual(boxes, [b])
        self.assertEqual(len(ev[0]["query_matches"]), 2)

    def test_fallback(self):
        im = Image.new("RGB", (512, 512))
        def empty(tile, names):
            return []
        def fallback(tile, names):
            return [(.8, [5, 5, 20, 20], "ship")] if tile.width == 512 else []
        entries = [{"id":"target", "category":"ship"}]
        boxes, ev, _ = retrieve(im, entries, empty, fallback)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(ev[0]["detector"], "ITC")
        self.assertEqual(detect(im, ["ship"], empty), [])

    def test_pipeline_with_synthetic_backends(self):
        def parse(prompt, row):
            return dict(entities=[dict(id="target", category="ship")])
        def lae(tile, names):
            if tile.width != 512:
                return []
            return [(.9-i*.1, [x, 30, x+20, 60], "ship") for i, x in enumerate((5, 120, 450))]
        calls = []
        def jev(payload):
            calls.append(len(payload["assets"]))
            return "03" if len(calls) == 1 else "01"
        def segment(image, box, points):
            self.assertEqual(len(points), 1)
            return Image.new("1", image.size)
        _, log = predict(Image.new("RGB", (512, 512)), "example", "A ship",
                         parse=parse, lae=lae, itc=None, jev=jev,
                         ground=lambda *_: None, segment=segment)
        self.assertEqual(calls, [1, 2])
        self.assertEqual(set(log["shortlist"]), {2, 3})
        self.assertEqual(log["selected"], log["shortlist"][0])

    def test_scores(self):
        self.assertEqual(metrics([(1, 2), (0, 0)]), (25., 50.))
        im = Image.new("1", (12, 12), 1)
        self.assertEqual(count_pixels(im, im), (480**2, 480**2))


if __name__ == "__main__":
    unittest.main()
