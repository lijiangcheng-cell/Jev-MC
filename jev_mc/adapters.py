"""Adapters for already-initialized models. No credentials or network clients."""
import json


def itc_adapter(model, postprocessor, device="cuda"):
    """ITC-OVAD with LAE-1M weights. Both objects must be deployed in eval mode."""
    import torch
    from torchvision.transforms import Compose, Resize, ToTensor
    transform = Compose([Resize((800, 800)), ToTensor()])

    @torch.inference_mode()
    def detect(tile, queries):
        x = transform(tile)[None].to(device)
        dims = torch.tensor([list(tile.size)], dtype=torch.float32, device=device)
        labels, boxes, scores = postprocessor(model(x, class_text=[queries]), dims)
        return [(s, b, queries[i]) for i, b, s in
                zip(labels[0].tolist(), boxes[0].tolist(), scores[0].tolist())
                if 0 <= i < len(queries)]
    return detect


def lae_adapter(inferencer):
    """MMDetection-style LAE-DINO inferencer, one text category per prompt entity."""
    import numpy as np

    def detect(tile, queries):
        result = inferencer(np.asarray(tile)[:, :, ::-1].copy(), texts=". ".join(queries) + ".",
                            custom_entities=True, return_vis=False, no_save_vis=True,
                            no_save_pred=True, print_result=False)
        pred = result["predictions"][0]
        return [(s, b, queries[i]) for i, b, s in
                zip(pred["labels"], pred["bboxes"], pred["scores"])
                if 0 <= i < len(queries)]
    return detect


def text_parser(generate):
    """generate(messages) must return the parser's JSON text."""
    def parse(system_prompt, row):
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(row, ensure_ascii=False)}]
        return json.loads(generate(messages))
    return parse


def jev_adapter(submit):
    """submit(request) handles transport and returns a decoded Jev response."""
    def choose(request):
        answer = submit(request)
        if answer.get("model") != request["model"]:
            raise ValueError("Unexpected Jev model version")
        choice = answer["answers"]["target"]["choice"]
        if choice not in request["questions"]["target"]["criteria"]:
            raise ValueError("Unknown option")
        return choice
    return choose
