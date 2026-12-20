<h1>
<picture>
  <source media="(prefers-color-scheme: dark) and (prefers-reduced-motion: no-preference)" srcset="docs/jev-mc-choices-dark.svg">
  <source media="(prefers-color-scheme: dark)" srcset="docs/jev-mc-choices-still-dark.svg">
  <source media="(prefers-reduced-motion: no-preference)" srcset="docs/jev-mc-choices.svg">
  <img src="docs/jev-mc-choices-still.svg" width="100%" alt="Jev-MC. An illustration of five aircraft, a shortlist of 02 and 03, and the final choice of 03.">
</picture>
</h1>

**Robust Training-Free Referring Remote Sensing Image Segmentation via Visual Multiple Choice**

[Results](#results) · [Evaluate](#evaluation) · [Rewrites](data/rrsisd_rewrites.jsonl) · [RISBench](https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0) · [Setup](docs/INFERENCE.md)

Given a remote sensing image and a sentence, Jev-MC asks Jev to choose the described object from a set of numbered detections. SAM 3 segments the selected object. All models remain frozen.

[![Jev-MC on RRSIS-D image 18303. Jev shortlists fields 02 and 03, then selects field 03 for segmentation.](docs/jev-mc-workflow.png)](docs/jev-mc-workflow.png)

*RRSIS-D, image 18303.* The description asks for a field slightly smaller than the one in the middle. Resizing both crops to 384 × 384 obscures the size difference. Jev can still compare the original box dimensions and selects field 03 (105 × 108 pixels) over field 02 (123 × 129).

## Method

[Qwen3-VL-32B](jev_mc/parser_prompt.txt) extracts the target, landmarks and constraints from the sentence. [LAE-DINO](jev_mc/pool.py) detects candidate instances. We use ITC-OVAD only when LAE-DINO finds no target. After deduplication we keep at most ten boxes.

With three or more boxes, [Jev](jev_mc/selection.py) first selects a pair in the full image, then compares the two crops. Each decision uses the original sentence and the parsed constraints. With two boxes we go straight to the crop comparison. A single box goes directly to segmentation. An empty set returns an empty mask.

[SAM 3](jev_mc/pipeline.py) receives the selected box and its center. We add an independent Qwen point if it falls inside the box and differs from the center. The selector never sees that point.

<details>
<summary>Selection trace for image 18303</summary>

Four candidate boxes give six unordered pairs. Global option `04` corresponds to boxes `02` and `03`. The local comparison displays them in the order `[03, 02]`. Local option `01` therefore selects box `03` in the full image.

The point prediction was invalid for this example. SAM 3 used the box and its center alone. The predicted mask overlapped the reference by 3,080 pixels out of a union of 3,335 pixels (92.35% IoU).

[Selection records](data/rrsisd_selection.jsonl) · [Pixel counts](data/rrsisd_scores.csv) · [Test for the ID mapping](tests/test_pipeline.py)

</details>

## Results

### RRSIS-D and RISBench

We used the same models, prompts and thresholds on both test sets. Each entry reports mIoU / oIoU (%). The last row gives the difference in percentage points relative to the published GeoSelect results.

| Method | RRSIS-D (3,481) | RISBench (16,159) |
|:---|---:|---:|
| GeoSelect | 58.86 / 59.48 | 55.27 / 55.88 |
| Jev-MC | **61.09 / 66.80** | **59.07 / 62.11** |
| Difference | +2.23 / +7.32 | +3.80 / +6.23 |

### Robustness to rephrasing

We rewrote each of the 3,481 RRSIS-D test expressions once, keeping the image and target mask fixed. In the example above, the target is slightly smaller than the field in the middle. The rewrite describes the same relation from the other field’s perspective.

> Use the baseball field in the middle as the reference for size. It is a little larger than the baseball field you need to outline.

For this image, Jev-MC scored 92.35% IoU on the original expression and 0% on the rewrite. Across the full test set, mIoU fell by 1.68 percentage points.

| Method | Original (%) | Rewritten (%) | Δ (points) |
|:---|---:|---:|---:|
| Jev-MC | **61.09 / 66.80** | **59.41 / 65.70** | −1.68 / −1.10 |
| GeoSelect | 58.89 / 59.57 | 54.71 / 55.48 | −4.18 / −4.09 |
| RSVG-ZeroOV | 33.96 / 22.88 | 32.51 / 23.13 | −1.45 / +0.25 |
| Qwen2.5-VL-7B + SAM 2 | 29.39 / 33.02 | 25.88 / 27.77 | −3.51 / −5.25 |
| SAM 3 (sentence) | 12.29 / 13.81 | 4.24 / 7.61 | −8.05 / −6.20 |

Each entry reports mIoU / oIoU. We used the same implementation for both runs of each method and computed changes before rounding. The GeoSelect original score here comes from our paired run. The benchmark table above uses the published score.

#### Target retention after rephrasing

We compared Jev-MC and GeoSelect on the 2,099 original expressions for which both reached IoU ≥ 0.5. Each mark represents one expression, grouped by which methods still reached that threshold after rephrasing.

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/jev-mc-matches-compact-dark.png">
  <source media="(max-width: 640px)" srcset="docs/jev-mc-matches-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/jev-mc-matches-dark.png">
  <img src="docs/jev-mc-matches.png" width="100%" alt="After rephrasing, both methods matched 1,802 targets, Jev-MC alone matched 203, GeoSelect alone matched 62, and neither matched 32.">
</picture>

Jev-MC retained **2,005 matches (95.52%)** and GeoSelect retained **1,864 (88.80%)**. Of the 265 rewrites where only one method retained the target, 203 favored Jev-MC and 62 favored GeoSelect.

#### Effect of the rewrite rule

<picture>
  <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="docs/jev-mc-rewrites-compact-dark.png">
  <source media="(max-width: 640px)" srcset="docs/jev-mc-rewrites-compact.png">
  <source media="(prefers-color-scheme: dark)" srcset="docs/jev-mc-rewrites-dark.png">
  <img src="docs/jev-mc-rewrites.png" width="100%" alt="Jev-MC mIoU for each of nine rewrite families. Reversing a relation had the largest drop, 12.15 percentage points across 404 pairs. The table below gives both scores.">
</picture>

*Jev-MC on RRSIS-D.* Reversals of spatial or comparative relations showed the largest drop in mIoU (12.15 percentage points across 404 pairs). The two largest gains come from groups with fewer than 20 pairs each. Each [rule](docs/DATA.md#rewrite-families) applies to a different subset, and changes are calculated before rounding.

<details>
<summary>Original and rewritten scores by family</summary>

| Rewrite family | Pairs | Original mIoU (%) | Rewritten mIoU (%) |
|:---|---:|---:|---:|
| Location first | 847 | 62.44 | 61.40 |
| Separate region and attributes | 621 | 67.03 | 66.41 |
| Move a modifier | 585 | 60.09 | 60.59 |
| Split a conjunction | 413 | 68.22 | 66.84 |
| Reverse a relation | 404 | 47.69 | 35.53 |
| Split a diagonal into two axes | 390 | 59.73 | 59.92 |
| Landmark first | 188 | 55.86 | 55.62 |
| Restate a shape | 18 | 61.68 | 89.05 |
| Recast a relational clause | 15 | 42.64 | 47.21 |

To verify the breakdown, join the [rewrite families](data/rrsisd_rewrites.jsonl) and [pixel counts](data/rrsisd_scores.csv) by `sample_id`. Compute intersection divided by union for each expression, then average within each family.

</details>

### Instance selection

Holding detections and the SAM 3 prompting rule fixed, Jev-MC improves mIoU by **12.41 points** over selecting the highest-scoring detection.

| Selection rule | mIoU (%) | oIoU (%) |
|:---|---:|---:|
| Highest detector score | 48.68 | 55.08 |
| Jev, one pass | 60.91 | 66.77 |
| Jev, two stages | **61.09** | **66.80** |

The global stage adds 1,310 calls on RRSIS-D. Compared with one pass, the gains are 0.18 mIoU and 0.03 oIoU points. Both paired 95% confidence intervals include zero.

<details>
<summary>Evaluation protocol and verification limits</summary>

We score masks on a 480 × 480 grid. mIoU averages per-expression IoU. oIoU divides total intersection by total union. RRSIS-D test predictions informed the selector design. Earlier experiments also explored RISBench.

For RRSIS-D, the evaluator uses per-expression intersections and unions. For RISBench, it uses all 16,159 archived IoUs for mIoU and the original aggregate counts for oIoU. Pixel checks covered 16,149 predictions. Ten archived predictions could not be decoded, so their rechecked count fields remain blank. [Verification details](docs/DATA.md#risbench)

</details>

## Evaluation

To verify the archived Jev-MC scores, run the following commands with Python 3.11 or later. This step requires only the standard library.

```bash
git clone https://github.com/lijiangcheng-cell/Jev-MC.git
cd Jev-MC
python -m jev_mc.evaluate
```

The evaluator replays the recorded selections and computes scores for RRSIS-D, its rewrites and RISBench. It runs offline without downloading images or calling models. The baseline and ablation results are reported in the paper and require separate experiments to reproduce.

To [evaluate new masks](docs/DATA.md#score-fresh-masks), install the image dependencies and name each prediction by sample ID. For RRSIS-D, use the same names for the reference masks. For RISBench, keep the original reference filenames.

```bash
python -m pip install -r requirements.txt
python -m jev_mc.evaluate --dataset rrsisd --predictions predicted --truth truth
python -m jev_mc.evaluate --dataset risbench --predictions predicted --truth mask
```

## Datasets

- **RRSIS-D.** Obtain the original images, expressions and masks from the authors following the [dataset instructions](docs/DATA.md#rrsis-d). We provide the [test index](data/rrsisd_index.csv), [selection records](data/rrsisd_selection.jsonl) and [scores](data/rrsisd_scores.csv).
- **RRSIS-D rewrites.** The [rewritten expressions](data/rrsisd_rewrites.jsonl) share sample IDs with the original test set. The rules can introduce ambiguity. The rewrites have not been individually verified by human annotators.
- **RISBench.** The [test images and masks](https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0) are split into six independent archives (7.31 GB total). Verify each archive against its [checksum](data/risbench_parts.csv). The repository includes the [test manifest](data/risbench_test.jsonl) and [scores](data/risbench_scores.csv).

## Inference and tests

The [integration guide](docs/INFERENCE.md) describes the model interfaces and the [batch inference script](tools/infer.py). New predictions require compatible model runtimes and authorized access to Jev. This repository excludes model weights, hosted service clients and cluster configuration. The refactored adapters have not been validated end to end against the original deployment.

The offline tests use the same dependencies as mask evaluation.

```bash
python -m unittest discover -s tests -v
```

## License

The [MIT License](LICENSE) applies to the original Jev-MC code. Datasets, evaluation records, model weights and third-party software retain their respective terms. See [NOTICE.md](NOTICE.md) for attribution.

The header uses five aircraft masks from [RISBench](NOTICE.md#risbench) by Zhe Dong, Yuzhe Sun, Yanfeng Gu and Tianzhu Liu ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). We scaled and recolored the masks and animated the two selection steps. The aircraft choices are illustrative.
