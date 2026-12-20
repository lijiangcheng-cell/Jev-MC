# Jev-MC

**Robust Training-Free Referring Remote Sensing Image Segmentation via Visual Multiple Choice**

Jev-MC assigns an ID to each candidate box. With three or more candidates, a global question selects a pair. A local question compares enlarged crops of those two candidates. Both questions use the original expression and its structured parse. The winning scene box and positive points prompt SAM 3.

## Check the reported scores offline

From the repository root with Python 3.11 or newer, run

    python -m jev_mc.evaluate

This command uses the standard library. It checks sample alignment, replays recorded pair choices and local-to-scene ID mapping, and computes the following scores. No model is loaded. Replaying a recorded decision does not test whether a new model call would return that choice.

| Evaluation | Expressions | mIoU (%) | oIoU (%) |
|---|---:|---:|---:|
| RRSIS-D test | 3,481 | 61.09 | 66.80 |
| RRSIS-D rewrites | 3,481 | 59.41 | 65.70 |
| RISBench test | 16,159 | 59.07 | 62.11 |

RRSIS-D uses per-expression intersection and union counts. RISBench mIoU uses the full archived score table. RISBench oIoU uses the original aggregate counts. During release preparation 10 historical prediction files could not be decoded. Their original IoUs remain available, with the rechecked counts left blank. This affects independent checks of those predictions only. See [Data and verification](docs/DATA.md).

## Use the code

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v

- [Candidate construction](jev_mc/pool.py) covers query construction, tiled retrieval, per-query suppression, fallback and box deduplication.
- [Instance selection](jev_mc/selection.py) builds both visual questions, enumerates pairs and maps local answers to original boxes.
- [Inference](jev_mc/pipeline.py) combines the modules and prepares SAM 3 prompts. [Model integration](docs/INFERENCE.md) defines the required model callbacks and the batch command.
- [Evaluation](jev_mc/evaluate.py) also scores locally supplied predictions against single-channel reference masks.

This is a portable refactoring of the experimental pipeline. It includes the selection logic, prompt construction, detector and segmentation adapters, evaluation code and recorded decisions. The original cluster scheduler, hosted model clients, weights and machine configuration are excluded. Fresh inference requires compatible model runtimes and authorized access to the selector. The offline tests do not exercise live model services.

## Get the data

See [Data and verification](docs/DATA.md) for instructions, schemas, known limitations and the nine rewrite families. Obtain RRSIS-D from the original authors. The test index and all 3,481 rewrites are included here. RISBench test images and masks are distributed separately in six independent archives under Releases. Verify each download against [the archive checksums](data/risbench_parts.csv).

The methods were developed with access to RRSIS-D test predictions, and earlier experiments explored RISBench. These results describe the reported experimental setting.

## Attribution

The original Jev-MC code is released under the [MIT License](LICENSE). This grant excludes datasets, evaluation records, model weights and third-party software.

See [NOTICE.md](NOTICE.md) for sources and licensing scope. This repository does not transfer ownership of third-party datasets or models.
