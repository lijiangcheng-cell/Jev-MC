# Jev-MC

**Robust Training-Free Referring Remote Sensing Image Segmentation via Visual Multiple Choice**

This repository contains the Jev-MC implementation, evaluation records for RRSIS-D and RISBench, and [3,481 rewritten RRSIS-D expressions](data/rrsisd_rewrites.jsonl).

## Method

Jev-MC formulates instance selection as a multiple-choice problem over numbered detections. Qwen3-VL extracts target and landmark descriptions for LAE-DINO. When three or more candidates remain, Jev shortlists two in the full scene and compares their enlarged crops. Both stages use the original expression and its parsed constraints. SAM 3 segments the selected instance using box and point prompts. All models remain frozen.

[![Jev-MC pipeline showing candidate detection, global shortlisting, local comparison and mask prediction.](docs/jev-mc-workflow.png)](docs/jev-mc-workflow.png)

*Figure 1. Jev-MC on RRSIS-D image 18303. Jev shortlists fields 02 and 03. The original box dimensions distinguish the smaller field (03) after the two crops have been resized to the same resolution.*

## Results

### RRSIS-D and RISBench

We used the same models, prompts and thresholds on both test sets. Each entry reports mIoU / oIoU (%). The last row gives the difference in percentage points relative to the published GeoSelect results.

| Method | RRSIS-D (3,481) | RISBench (16,159) |
|:---|---:|---:|
| GeoSelect | 58.86 / 59.48 | 55.27 / 55.88 |
| Jev-MC | **61.09 / 66.80** | **59.07 / 62.11** |
| Difference | +2.23 / +7.32 | +3.80 / +6.23 |

### Robustness to rephrasing

We applied one of [nine rewrite rules](docs/DATA.md#rewrite-families) to each RRSIS-D test expression, keeping the image and target mask fixed. We reran both methods on the original and rewritten expressions. The GeoSelect scores below are from these paired runs.

| Method | Original mIoU / oIoU (%) | Rewritten mIoU / oIoU (%) | Change (points) |
|:---|---:|---:|---:|
| GeoSelect | 58.89 / 59.57 | 54.71 / 55.48 | −4.18 / −4.09 |
| Jev-MC | **61.09 / 66.80** | **59.41 / 65.70** | −1.68 / −1.10 |

Both methods achieved IoU ≥ 0.5 on 2,099 original expressions. After rephrasing, Jev-MC retained this level in 2,005 of these cases (95.52%) and GeoSelect in 1,864 (88.80%).

### Instance selection ablation

On RRSIS-D, we held the detections and SAM 3 prompting rule fixed. Two-stage selection improved mIoU by 12.41 points over detector confidence ranking.

| Selection rule | mIoU (%) | oIoU (%) |
|:---|---:|---:|
| Highest detector score | 48.68 | 55.08 |
| Jev, one pass | 60.91 | 66.77 |
| Jev, two stages | **61.09** | **66.80** |

<details>
<summary>Evaluation protocol and scope</summary>

We score masks on a 480 × 480 grid. mIoU averages the IoU of individual expressions. oIoU divides the total intersection by the total union. RRSIS-D test predictions informed the selector design. Earlier experiments also explored RISBench.

For RRSIS-D, the evaluator uses per-expression intersection and union counts. For RISBench, it uses all archived IoUs for mIoU and the original aggregate counts for oIoU. Ten RISBench prediction files could not be decoded during release preparation. Their original IoUs are available, but their rechecked pixel counts are blank. See [Data and verification](docs/DATA.md).

</details>

## Quick start

To verify the archived Jev-MC scores, run the following commands with Python 3.11 or later. This step requires only the standard library.

```bash
git clone https://github.com/lijiangcheng-cell/Jev-MC.git
cd Jev-MC
python -m jev_mc.evaluate
```

The evaluator replays the recorded selections and computes scores for RRSIS-D, its rewrites and RISBench. It runs offline without downloading images or calling models. The baseline and ablation results are reported in the paper and require separate experiments to reproduce.

## Datasets

- **RRSIS-D.** Obtain the original images, expressions and masks from the authors following the [dataset instructions](docs/DATA.md#rrsis-d). We provide the [test index](data/rrsisd_index.csv), [selection records](data/rrsisd_selection.jsonl) and [scores](data/rrsisd_scores.csv).
- **RRSIS-D rewrites.** The [rewritten expressions](data/rrsisd_rewrites.jsonl) share sample IDs with the original test set. The rules can introduce ambiguity. The rewrites have not been individually verified by human annotators.
- **RISBench.** The [test images and masks](https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0) are split into six independent archives (7.31 GB total). Verify each archive against its [checksum](data/risbench_parts.csv). The repository includes the [test manifest](data/risbench_test.jsonl) and [scores](data/risbench_scores.csv).

## Inference and tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests run offline. For new predictions, follow the [model setup and batch inference instructions](docs/INFERENCE.md). Inference requires compatible model runtimes and authorized access to Jev. Predictions may differ from the archived runs.

The implementation includes [candidate construction](jev_mc/pool.py), [instance selection](jev_mc/selection.py), [mask prediction](jev_mc/pipeline.py) and [evaluation](jev_mc/evaluate.py). Model weights, hosted service clients, the cluster scheduler and machine-specific settings are excluded.

## License

The [MIT License](LICENSE) applies to the original Jev-MC code. Datasets, evaluation records, model weights and third-party software retain their respective terms. See [NOTICE.md](NOTICE.md) for attribution.
