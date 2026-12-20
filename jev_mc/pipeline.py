"""Run the paper pipeline with explicit model dependencies."""
from pathlib import Path
from .pool import entities, retrieve
from .selection import positive_points, question, select


def predict(image, sample_id, expression, *, parse, lae, itc, jev, ground, segment):
    from PIL import Image
    image = image.convert("RGB")
    prompt = Path(__file__).with_name("parser_prompt.txt").read_text(encoding="utf8")
    raw = parse(prompt, {"expression": expression})
    parsed = {k: raw.get(k, []) for k in ("entities", "spatial", "operations", "unresolved")}
    sample = dict(expression=expression, entities=entities(parsed), parsed=parsed)
    boxes, evidence, refs = retrieve(image, sample["entities"], lae, itc)

    def ask(stage, ids):
        payload = question(sample, image, boxes, evidence, refs, ids, stage == "global")
        return jev(payload)

    ids, final = select(sample_id, len(boxes), ask)
    log = dict(boxes=boxes, evidence=evidence, shortlist=ids, selected=final)
    if final is None:
        return Image.new("1", image.size), log
    box = boxes[final-1]
    points = positive_points(box, ground(image, expression))
    log["points"] = points
    return segment(image, box, points), log


def sam3_segmenter(model, processor, device="cuda"):
    """Wrap an initialized SAM 3 image model with instance interactivity enabled."""
    import numpy as np
    import torch
    from PIL import Image

    def segment(image, box, points):
        with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
            state = processor.set_image(image)
            masks, _, _ = model.predict_inst(
                state, box=np.asarray(box, np.float32), point_coords=np.asarray(points, np.float32),
                point_labels=np.ones(len(points), np.int32), multimask_output=False,
                normalize_coords=True, return_logits=False)
        return Image.fromarray(masks[0].astype(bool))
    return segment
