<h1 align="center">Jev-MC</h1>

<p align="center">
  <strong>Robust Training-Free Referring Remote Sensing Image Segmentation<br>via Visual Multiple Choice</strong>
</p>

<p align="center">
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="docs/INFERENCE.md">Model setup</a> &nbsp; · &nbsp;
  <a href="data/rrsisd_rewrites.jsonl">3,481 rewrites</a> &nbsp; · &nbsp;
  <a href="https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0">RISBench downloads</a> &nbsp; · &nbsp;
  <a href="LICENSE">MIT license</a>
</p>

<p align="center">
  <a href="#results"><img src="docs/jev-mc-results.svg" width="100%" alt="Jev-MC mIoU on RRSIS-D 61.09%, RISBench 59.07%, and RRSIS-D rewrites 59.41%."></a>
</p>

**Which baseball field is slightly smaller than the one in the middle?** The detector ranks field **01** highest. Jev narrows the choice to **02** and **03** using the full scene. Jev then compares the enlarged views and original box sizes, selects **03**, and passes the box to SAM 3 for segmentation.

<p align="center">
  <a href="docs/jev-mc-workflow.png"><img src="docs/jev-mc-workflow.png" width="100%" alt="Jev-MC workflow. Qwen3-VL parses the expression, LAE-DINO detects four baseball fields, Jev selects field 03 in two steps, and SAM 3 produces the mask."></a>
  <br>
  <sub>RRSIS-D · Example 18303 &nbsp; · &nbsp; <a href="docs/jev-mc-workflow.png">Open the full-resolution figure</a></sub>
</p>

Jev-MC turns instance selection into a **visual multiple-choice question** over numbered detections. Both decisions use the original expression alongside the parsed constraints, so a clue omitted during parsing can still influence the answer. All models stay frozen.

## Results

### Transfer across benchmarks

We kept the same models, prompts and thresholds on both test sets. Scores are percentages. Gains are percentage points over the published GeoSelect results.

| Test set | Expressions | GeoSelect mIoU / oIoU | Jev-MC mIoU / oIoU | Gain |
|:---|---:|---:|---:|---:|
| RRSIS-D | 3,481 | 58.86 / 59.48 | **61.09 / 66.80** | +2.23 / +7.32 |
| RISBench | 16,159 | 55.27 / 55.88 | **59.07 / 62.11** | +3.80 / +6.23 |

### What changes when the wording changes?

We rewrote each RRSIS-D test expression once using [nine rules](docs/DATA.md#rewrite-families), keeping the image and target mask fixed. We reran both methods on both versions, so the GeoSelect starting scores differ slightly from its published results above.

| Paired runs | Original mIoU | Rewritten mIoU | Change | Retained IoU ≥ 0.5 |
|:---|---:|---:|---:|---:|
| GeoSelect | 58.89 | 54.71 | −4.18 | 1,864 / 2,099 (88.80%) |
| **Jev-MC** | **61.09** | **59.41** | **−1.68** | **2,005 / 2,099 (95.52%)** |

The last column counts only the 2,099 examples where **both** methods reached IoU ≥ 0.5 on the original expression. The mIoU columns cover all 3,481 examples. On the rewrites, Jev-MC scored **65.70% oIoU**, down 1.10 points from 66.80%.

### How much does instance selection matter?

With the same detections and SAM 3 box-and-point prompting rule on RRSIS-D, replacing the highest-scoring box with Jev’s choice raised mIoU by **12.41 points**.

| Selection rule | mIoU (%) | oIoU (%) |
|:---|---:|---:|
| Highest detector score | 48.68 | 55.08 |
| Jev, one pass | 60.91 | 66.77 |
| **Jev, global shortlist and local comparison** | **61.09** | **66.80** |

<details>
<summary>Evaluation protocol and verification limits</summary>

We score masks on a 480 × 480 grid. mIoU averages per-expression IoU. oIoU divides the total intersection by the total union. The selector was developed with access to RRSIS-D test predictions. Earlier experiments also explored RISBench.

The offline evaluator checks Jev-MC using archived records. RRSIS-D has per-expression intersection and union counts. RISBench mIoU uses all archived IoUs, and oIoU uses the original aggregate counts. Ten RISBench prediction files could not be decoded during release preparation. Their original IoUs remain in the table, but their rechecked pixel counts are blank.

The baseline and ablation comparisons here come from the paper. The offline command below verifies the three Jev-MC results at the top of this page. See [Data and verification](docs/DATA.md) for details.

</details>

## Quick start

**Verify the reported scores offline** with Python 3.11 or newer. This uses only the standard library and requires no model calls or image downloads.

```bash
git clone https://github.com/lijiangcheng-cell/Jev-MC.git
cd Jev-MC
python -m jev_mc.evaluate
```

The evaluator checks sample alignment, replays recorded pair choices and maps local IDs back to the scene. [Fresh inference](docs/INFERENCE.md) requires model backends and can produce different predictions.

## Get the data

| Resource | Included here | Additional files |
|:---|:---|:---|
| RRSIS-D | [Test index](data/rrsisd_index.csv) · [Recorded decisions](data/rrsisd_selection.jsonl) · [Scores](data/rrsisd_scores.csv) | [Obtain images, expressions and masks from the authors](docs/DATA.md#rrsis-d) |
| RRSIS-D rewrites | [3,481 expressions](data/rrsisd_rewrites.jsonl) · [Rewrite rules](docs/DATA.md#rewrite-families) | Use the same RRSIS-D images and target masks |
| RISBench | [Test manifest](data/risbench_test.jsonl) · [Scores](data/risbench_scores.csv) · [Checksums](data/risbench_parts.csv) | [Six independent archives, 7.31 GB](https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0) |

Verify each RISBench archive against its checksum before use. The rule-based rewrites can introduce ambiguity and have not been individually verified by human annotators.

## Inference and tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

| Module | What it does |
|:---|:---|
| [Candidate construction](jev_mc/pool.py) | Builds detector queries, searches image tiles, handles empty pools and deduplicates boxes. |
| [Instance selection](jev_mc/selection.py) | Enumerates candidate pairs, builds the visual questions and maps the local answer to a scene ID. |
| [Mask prediction](jev_mc/pipeline.py) | Connects model backends and prepares box and point prompts for SAM 3. |
| [Evaluation](jev_mc/evaluate.py) | Checks archived decisions and scores local predictions against single-channel reference masks. |

This portable implementation includes the selection logic, prompts, model adapters and evaluation code. It excludes the original cluster scheduler, hosted model clients, weights and machine configuration. The offline tests do not exercise live services. For new predictions, follow the [backend setup and batch inference instructions](docs/INFERENCE.md). You will need compatible model runtimes and authorized access to Jev.

## Attribution

The [MIT License](LICENSE) covers the original Jev-MC code. Datasets, evaluation records, model weights and third-party software retain their respective terms. See [NOTICE.md](NOTICE.md) for sources and licensing scope.
