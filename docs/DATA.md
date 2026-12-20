# Data and verification

All commands run from the repository root. File names are relative. Use the sample ID as a string.

## RRSIS-D

1. On GitHub, find the authors' repository **Lsan2401/RMSIN**. Follow the dataset instructions in its README for RRSIS-D, including the annotation folder and JPEGImages. RefSegRS is a different dataset.
2. Use the test split. The file data/rrsisd_index.csv maps each sample to ref_id, sent_id, ann_id, image_id and file_name.
3. Rebuild local manifests with the official annotation records.

       python tools/prepare_rrsisd.py "rrsisd/refs(unc).p" generated

The command expects plain annotation records and refuses arbitrary class loading. It writes original.jsonl and rewritten.jsonl under a new directory. If you already exported one sample_id and expression per JSON line, use the following alternative to build a paired file.

    python tools/join_rewrites.py generated/original.jsonl paired.jsonl

Keep the same image and target annotation for both sides. The supplied rewrites are the exact evaluation texts. This release excludes the original RRSIS-D text corpus, images and reference masks. It supplies no training or validation split.

### Rewrite families

Each record in data/rrsisd_rewrites.jsonl contains sample_id, family and rewritten. The intended referent stays fixed. The rules can introduce ambiguity, so do not treat them as independently human-verified descriptions.

| Family | Count | Change |
|---|---:|---|
| location_reordered | 847 | Put the location before the request |
| attributes | 621 | Separate the region from the object's attributes |
| attribute_reordered | 585 | Move a modifier after the noun |
| attribute_conjunction | 413 | Split a conjunction into separate conditions |
| inverse | 404 | Exchange the roles in a comparison and invert its predicate |
| region_axes | 390 | Express a diagonal direction along two axes |
| anchor | 188 | Introduce the landmark first |
| shape_reordered | 18 | Restate a shape description |
| relational_clause | 15 | Recast the relation as a clause |

### Selection and scores

The original-expression trace in data/rrsisd_selection.jsonl uses **one-based IDs**, with boxes stored in scene order. Each box is [left, top, right, bottom] in the original image. Evidence records contain the source detector and per-query scores. The optional point is the independent visual grounding result before the in-box test. The shortlist is stored in display order. An empty pool has no selected ID. A single candidate needs no question. Two candidates bypass the global stage.

Example test_ref18303_sent18303 has four candidates. Pair option 04 selects scene IDs 02 and 03. In local display order [3, 2], choosing local option 01 selects scene ID 03. No image is needed to check this mapping.

The score CSV records intersection and union counts at 480 by 480 for each original and rewritten expression. The transcript of the original selector contains 1,310 global and 2,211 local decisions. It should never be used as input to a blind evaluation.

## RISBench

Find the original distribution under **HIT-SIRS/CroBIM** on GitHub. Our six test archives are independent ZIP files. Place them together in a directory and verify them before extracting.

    python tools/check_assets.py ../assets

Extract all six into the same destination, preserving img_rgb and mask. The test manifest data/risbench_test.jsonl has 16,159 rows and 16,158 unique image/mask file pairs. The two rows for test_979_0.png have different expressions. Keep both. Each image and mask is 512 by 512. The checksum inventory appears in data/risbench_parts.csv. Attribution and changes are in [NOTICE.md](../NOTICE.md).

The original per-expression IoUs are in data/risbench_scores.csv. The two count columns come from a later pixel-level check of archived predictions. Ten predictions at manifest indices 04473 through 04482 were unreadable, so both count cells are blank for those rows. Do not replace missing counts with zero. All other rows agree with the recorded IoUs. For the full oIoU, use the independently archived totals in data/risbench_summary.json. The missing predictions are separate from the reference masks in the test archives.

## Score fresh masks

Use single-channel PNG files. Values greater than zero are foreground. Name every prediction by sample_id plus .png. For RRSIS-D, export one official target mask per sample using the annotation IDs in the index. For RISBench the truth directory uses the original file names.

    python -m jev_mc.evaluate --dataset rrsisd --predictions predicted --truth truth
    python -m jev_mc.evaluate --dataset risbench --predictions predicted --truth mask

Both masks are resized by nearest-neighbor interpolation to 480 by 480. An empty union contributes zero to mean IoU. Overall IoU divides total intersection by total union. Reported scores are percentages.
