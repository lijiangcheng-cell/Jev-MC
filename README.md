<p align="center">
  <img src="docs/jev-mc.svg" width="100%" alt="Jev-MC schematic. From three ships, Jev shortlists the two on the right, identifies ship 02 by its red deck, and prompts SAM 3 to segment it.">
</p>

<h1 align="center">Jev-MC</h1>

<p align="center">
  <strong>Robust Training-Free Referring Remote Sensing Image Segmentation<br>via Visual Multiple Choice</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp; · &nbsp;
  <a href="#results">Results</a> &nbsp; · &nbsp;
  <a href="docs/INFERENCE.md">Model setup</a> &nbsp; · &nbsp;
  <a href="data/rrsisd_rewrites.jsonl">3,481 rewrites</a> &nbsp; · &nbsp;
  <a href="https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0">RISBench downloads</a> &nbsp; · &nbsp;
  <a href="LICENSE">MIT license</a>
</p>

**Which ship matches the description?** In the illustration above, two ships have a red deck and two are on the right. Only ship **02** satisfies both conditions.

Jev-MC turns this decision into a visual multiple-choice question over numbered detections. With three or more candidates, Jev first selects a pair in the full scene, then compares enlarged crops. Both steps use the original expression and the parsed constraints. SAM 3 receives the selected box and positive points to produce the mask.

## Quick start

Run the following commands with Python 3.11 or newer. The offline evaluation needs only the standard library and makes no model calls.

```bash
git clone https://github.com/lijiangcheng-cell/Jev-MC.git
cd Jev-MC
python -m jev_mc.evaluate
```

The evaluator checks sample alignment, replays recorded pair choices and maps local IDs back to the scene. Fresh inference requires [model backends](docs/INFERENCE.md) and may produce different predictions.

## Results

| Evaluation | Expressions | mIoU (%) | oIoU (%) |
|---|---:|---:|---:|
| RRSIS-D test | 3,481 | **61.09** | 66.80 |
| RRSIS-D rewrites | 3,481 | **59.41** | 65.70 |
| RISBench test | 16,159 | **59.07** | 62.11 |

RRSIS-D uses per-expression intersection and union counts. RISBench mIoU uses the full archived score table. RISBench oIoU uses the original aggregate counts. During release preparation 10 historical prediction files could not be decoded. Their original IoUs remain available, with the rechecked counts left blank. This affects independent checks of those predictions only. See [Data and verification](docs/DATA.md).

## Inference and tests

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

- [Candidate construction](jev_mc/pool.py) covers query construction, tiled retrieval, per-query suppression, fallback and box deduplication.
- [Instance selection](jev_mc/selection.py) builds both visual questions, enumerates pairs and maps local answers to original boxes.
- [Inference](jev_mc/pipeline.py) combines the modules and prepares SAM 3 prompts. [Model integration](docs/INFERENCE.md) defines the required model callbacks and the batch command.
- [Evaluation](jev_mc/evaluate.py) also scores locally supplied predictions against single-channel reference masks.

This is a portable refactoring of the experimental pipeline. It includes the selection logic, prompt construction, detector and segmentation adapters, evaluation code and recorded decisions. The original cluster scheduler, hosted model clients, weights and machine configuration are excluded. Fresh inference requires compatible model runtimes and authorized access to the selector. The offline tests do not exercise live model services.

## Get the data

See [Data and verification](docs/DATA.md) for instructions, schemas, known limitations and the nine rewrite families. Obtain RRSIS-D from the original authors. The test index and all 3,481 rewrites are included here. RISBench test images and masks are distributed separately in [six independent archives](https://github.com/lijiangcheng-cell/Jev-MC/releases/tag/v1.0.0) totaling 7.31 GB. Verify each download against [the archive checksums](data/risbench_parts.csv).

The methods were developed with access to RRSIS-D test predictions, and earlier experiments explored RISBench. These results describe the reported experimental setting.

## Attribution

The original Jev-MC code is released under the [MIT License](LICENSE). This grant excludes datasets, evaluation records, model weights and third-party software.

See [NOTICE.md](NOTICE.md) for sources and licensing scope. This repository does not transfer ownership of third-party datasets or models.
