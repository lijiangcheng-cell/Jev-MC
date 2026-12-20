"""Build the two visual questions. No network or provider configuration here."""
import base64
import hashlib
import io
import itertools
import json
import math
from uuid import NAMESPACE_URL, uuid5


def pair_options(n):
    return list(itertools.combinations(range(1, n+1), 2))


def display_order(sample_id, pair):
    ids = sorted(pair)
    if hashlib.sha256(sample_id.encode()).digest()[-1] % 2:
        ids.reverse()
    return ids


def scene_view(image, boxes):
    from PIL import ImageDraw
    scene = image.convert("RGB")
    draw = ImageDraw.Draw(scene)
    for i, box in enumerate(boxes, 1):
        draw.rectangle(box, outline="yellow", width=2)
        x = max(0, min(scene.width-17, int(box[0])))
        y = max(0, min(scene.height-12, int(box[1])-13))
        draw.rectangle((x, y, x+17, y+12), fill="black")
        draw.text((x+1, y), f"{i:02}", fill="yellow")
    return scene


def window(box):
    x, y, r, b = box
    side = max(32, math.ceil(1.8 * max(r-x, b-y)))
    return math.floor((x+r-side)/2), math.floor((y+b-side)/2), side


def local_view(image, box, index):
    from PIL import Image, ImageDraw
    x, y, side = window(box)
    crop = image.crop((x, y, x+side, y+side)).convert("RGB")
    crop = crop.resize((384, 384), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(crop)
    scale = 384 / side
    coords = tuple((value-offset)*scale for value, offset in zip(box, (x,y,x,y)))
    draw.rectangle(coords, outline="yellow", width=2)
    draw.rectangle((0, 0, 17, 13), fill="black")
    draw.text((1, 0), f"{index:02}", fill="yellow")
    return crop


def attach(request, field, view):
    stream = io.BytesIO()
    view.save(stream, format="PNG")
    raw = stream.getvalue()
    ref = str(uuid5(NAMESPACE_URL, hashlib.sha256(raw).hexdigest()))
    request["state"][field] = ref
    request["assets"][ref] = dict(type="image", format="png",
                                  data_base64=base64.b64encode(raw).decode())


def question(sample, image, boxes, evidence, refs, ids, global_step):
    """ids contains one-based scene IDs in display order."""
    cat = next(e["category"] for e in sample["entities"] if e["id"] == "target")
    def row(i, category, box):
        l, t, r, b = box
        return f"{i} | {category} | {l:.2f} | {t:.2f} | {r-l:.2f} | {b-t:.2f}"
    def dump(x):
        return json.dumps(x, ensure_ascii=False)
    instruction = ("Select the unordered pair of distinct candidate IDs most likely to "
                   "contain the referred object. Return the two-digit option ID for that pair."
                   if global_step else "Select the single best candidate ID.")
    criteria = {f"{n:02}": row(f"{n:02}", cat, boxes[i-1]) for n, i in enumerate(ids, 1)}
    parsed = sample["parsed"]
    lines = [
        instruction,
        f"Image: {image.width} x {image.height} pixels. Coordinates are original-image pixels, top-left origin; X increases right, Y down.",
        "Original expression: " + sample["expression"],
        "Parsed text clues (attributes describe the requested entities): " + dump(sample["entities"]),
        "Parsed relations: " + dump(parsed["spatial"]),
        "Parsed operations: " + dump(parsed["operations"]),
        "Unresolved: " + dump(parsed["unresolved"]),
        "Candidate ID | Category | X | Y | W | H", *criteria.values(),
        "Reference-only detections | Category | X | Y | W | H",
        *[row(f"R{i}", r["category"], r["box"]) for i, r in enumerate(refs, 1)]]
    if any(e["id"] != "target" and e["category"] == cat for e in sample["entities"]):
        lines.append("The same-class reference may appear among the candidate boxes.")
    lines.extend([
        "Detector query matches per candidate (including near-duplicate detections). Scores are detector evidence, not verified properties.",
        dump({f"{n:02}": evidence[i-1] for n, i in enumerate(ids, 1)})])
    if global_step:
        criteria = {f"{k:02}": f"Candidates {a:02} and {b:02}"
                    for k, (a, b) in enumerate(pair_options(len(boxes)), 1)}
    target = dict(type="choice", instructions=instruction, criteria=criteria)
    request = dict(model="jev-1.14.0", state={"question_text": "\n".join(lines)},
                   questions={"target": target}, assets={})
    if global_step:
        attach(request, "image", scene_view(image, boxes))
    else:
        for n, i in enumerate(ids, 1):
            attach(request, f"candidate_{n:02}_context_crop", local_view(image, boxes[i-1], n))
    return request


def select(sample_id, count, choose):
    """choose(stage, ids) returns a two-digit option ID, never a coordinate."""
    if not 0 <= count <= 10:
        raise ValueError("Expected 0 to 10 candidates")
    if count < 2:
        return ([1], 1) if count else ([], None)
    pair = [1, 2]
    if count >= 3:
        pairs = pair_options(count)
        reply = choose("global", list(range(1, count+1)))
        options = {f"{i:02}": p for i, p in enumerate(pairs, 1)}
        if reply not in options:
            raise ValueError("Invalid pair choice")
        pair = options[reply]
    ids = display_order(sample_id, pair)
    reply = choose("local", ids)
    if reply not in ("01", "02"):
        raise ValueError("Invalid local choice")
    return ids, ids[int(reply)-1]


def positive_points(box, point=None):
    l, t, r, b = box
    center = [(l+r)/2, (t+b)/2]
    if point is not None and l <= point[0] <= r and t <= point[1] <= b and list(point) != center:
        return [list(point), center]
    return [center]
