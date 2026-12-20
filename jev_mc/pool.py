"""Query construction and detector evidence. All boxes use x1,y1,x2,y2."""
from collections import defaultdict
from math import isfinite

CATEGORIES = (
    "vehicle|baseball field|ground track field|windmill|ship|overpass|bridge|airport|"
    "dam|stadium|storage tank|tennis court|airplane|expressway service area|golf field|"
    "basketball court|train station|expressway toll station|chimney|harbor"
).split("|")


def entities(parsed):
    result = []
    for ent in parsed.get("entities", []):
        name = ent["category"].strip().lower()
        category = next((c for c in CATEGORIES if name == c or name.endswith(" " + c)), name)
        result.append(dict(ent, category=category, parsed_category=name))
    return result


def queries(items):
    lookup = {}
    for ent in items:
        category = ent["category"]
        lookup[category] = category
        words = [a for k in ("size", "color", "shape")
                 for a in ent.get("attributes", {}).get(k, []) if a]
        if words:
            lookup[" ".join(words + [category])] = category
    return lookup


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1]))
    return intersection / max(1e-12, area(a) + area(b) - intersection)


def duplicate(a, b):
    return iou(a, b) >= .85 and min(area(a), area(b)) >= .90 * max(area(a), area(b))


def views(size):
    if size not in ((800, 800), (512, 512)):
        raise ValueError("Expected a square 800 or 512 pixel benchmark scene")
    w, h = size
    side = 768 if w == 800 else 492
    yield (0, 0, w, h)
    for y in (0, h - side):
        for x in (0, w - side):
            yield (x, y, x + side, y + side)


def detect(image, names, detector):
    """Detector yields (score, box, query) in tile pixels, before cross-view NMS."""
    groups = defaultdict(list)
    for x, y, right, bottom in views(image.size):
        tile = image.crop((x, y, right, bottom))
        for score, box, label in detector(tile, sorted(names)):
            if label not in names or not all(isfinite(v) for v in [score, *box]):
                raise ValueError("Invalid detection")
            if score < .15:
                continue
            l, t, r, b = [max(0, min(float(v), limit)) for v, limit in zip(box, tile.size * 2)]
            if r > l and b > t:
                groups[label].append((float(score), [x+l, y+t, x+r, y+b], label))
    results = []
    for rows in groups.values():
        kept = []
        for det in sorted(rows, key=lambda x: -x[0]):
            if all(iou(det[1], b) <= .5 for _, b, _ in kept):
                kept.append(det)
        results.extend(kept)
    return results


def ranked(items, source):
    boxes = []
    for _, b, _ in sorted(items, key=lambda v: (-v[0], tuple(v[1]), v[2])):
        if not any(duplicate(b, c) for c in boxes):
            boxes.append(b)
        if len(boxes) == 10:
            break
    hits = [{} for _ in boxes]
    for score, b, query in items:
        i = boxes.index(b) if b in boxes else next(
            (k for k, c in enumerate(boxes) if duplicate(b, c)), None)
        if i is not None:
            hits[i][query] = max(score, hits[i].get(query, 0.))
    evidence = [dict(detector=source, query_matches=[
        dict(query=k, score=round(v, 5)) for k, v in sorted(row.items())]) for row in hits]
    return boxes, evidence


def retrieve(image, items, lae, itc):
    target = next((e["category"] for e in items if e["id"] == "target"), None)
    if not target or target == "__unresolved__":
        return [], [], []
    names = queries(items)
    raw = detect(image, names, lae)
    refs = [dict(category=names[k], box=b) for _, b, k in raw if names[k] != target]
    pool = [v for v in raw if names[v[2]] == target]
    source = "LAE"
    if not pool:
        pool = [v for v in detect(image, names, itc) if names[v[2]] == target]
        source = "ITC"
    boxes, evidence = ranked(pool, source)
    return boxes, evidence, refs
