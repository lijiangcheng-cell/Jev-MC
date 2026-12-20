# Model integration

The paper uses frozen models. The default score check and unit tests are offline. The batch command loads a trusted Python module that you provide separately. Only run it when the models are available and any model calls are authorized. An external selector receives the expression, candidate data and image views. Keep transport, credentials and all machine-specific settings outside this repository.

## Backend contract

An installed module must expose a build() function returning a dictionary of these six callables.

| Name | Arguments | Result |
|---|---|---|
| parse | system prompt, expression dictionary | The Qwen3-VL-32B JSON object with entities, spatial, operations and unresolved |
| lae | RGB Pillow tile, sorted list of queries | Iterable of (score, xyxy box, matching query text) |
| itc | Same inputs | Same format, only used on an empty LAE target pool |
| jev | Visual multiple-choice request | Two-digit option string from Jev 1.14.0 |
| ground | RGB image, expression string | Valid Qwen point in original pixels or None |
| segment | RGB image, selected xyxy box, list of positive points | Single-channel Pillow prediction |

The detector wrappers operate on a single view. Disable any duplicate tiling in your backend. Use LAE-DINO Swin-T and ITC-OVAD LAE-1M weights with their compatible upstream code. The LAE adapter assumes a detector that accepts custom text entities and returns zero-based category indices. If your runtime uses another interface, implement the tile callback directly. ITC expects a deployed model and postprocessor. For SAM 3 enable instance interactivity and supply its initialized image processor. The wrapper uses a single binary mask.

A minimal factory can be written in your local environment as follows. The objects in this example must already be initialized by that environment.

    from jev_mc.adapters import text_parser, lae_adapter, itc_adapter, jev_adapter
    from jev_mc.pipeline import sam3_segmenter

    def build():
        return dict(
            parse=text_parser(generate_text),
            lae=lae_adapter(lae_inferencer),
            itc=itc_adapter(itc_model, itc_postprocessor),
            jev=jev_adapter(submit_choice),
            ground=ground_in_image_pixels,
            segment=sam3_segmenter(sam_model, sam_processor),
        )

generate_text receives a list of chat messages and returns the model's JSON string. submit_choice accepts a request dictionary and returns a decoded response with model and answers.target.choice. The full parsing prompt is preserved in jev_mc/parser_prompt.txt. Auxiliary source bindings are excluded from the four fields of the selector input. The independent grounding result is not passed to the selector.

## Run

The manifest must contain one JSON object per line with sample_id, file_name and expression. Use a new output directory. The example assumes that a trusted module called my_backend is installed in the environment.

    python tools/infer.py data/risbench_test.jsonl img_rgb predictions --backend my_backend

For the paired test, run the original and rewritten manifests separately on the same images. Keep sample IDs stable. The display order of the shortlisted pair depends on the ID.

## Details for replication

- Views are the full image plus four corner crops. An 800 pixel scene uses 768 pixel tiles with a 32 pixel offset. A 512 pixel scene uses 492 pixel tiles with a 20 pixel offset.
- Scores below 0.15 are removed. Per-query nonmaximum suppression uses IoU 0.5. The second deduplication step merges nearly identical target boxes across queries using IoU 0.85 and a minimum area ratio of 0.90. Keep up to ten.
- Every unordered pair is an option. Local crops span 1.8 times the longer side, rounded up with a 32 pixel minimum. Resize to 384 by 384 using nearest-neighbor sampling.
- Model versions, detector wrappers, font rasterization and inference precision can affect predictions. This release validates the exported counts and decision mapping. The refactored live adapters have not been benchmarked end-to-end against the historical deployment.
