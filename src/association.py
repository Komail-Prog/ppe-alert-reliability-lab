import numpy as np


def box_center(box):
    box = np.asarray(box, dtype=float)
    return (box[:2] + box[2:]) / 2


def head_region(box, ratio=0.25):
    x1, y1, x2, y2 = box
    return [x1, y1, x2, y1 + (y2 - y1) * ratio]


def ioa(object_box, region_box):
    a = np.asarray(object_box, dtype=float)
    b = np.asarray(region_box, dtype=float)

    intersection = np.maximum(
        0,
        np.minimum(a[2:], b[2:]) -
        np.maximum(a[:2], b[:2])
    ).prod()

    area = np.maximum(0, a[2:] - a[:2]).prod()

    return float(intersection / area) if area > 0 else 0.0


def center_distance(box_a, box_b):
    return float(
        np.linalg.norm(
            box_center(box_a) - box_center(box_b)
        )
    )


def association_candidates(helmet_box, persons, use_head=False):
    candidates = []

    for person in persons:
        region = (
            head_region(person["bbox"])
            if use_head
            else person["bbox"]
        )

        candidates.append({
            "person_id": person["person_id"],
            "ioa": ioa(helmet_box, region),
            "distance": center_distance(helmet_box, region)
        })

    return candidates


def select_person(
    candidates,
    min_ioa=0.5,
    use_distance=False
):
    best_ioa = -1
    best_person = None
    best_distance = float("inf")

    for candidate in candidates:

        if candidate["ioa"] < min_ioa:
            continue

        if candidate["ioa"] > best_ioa:
            best_ioa = candidate["ioa"]
            best_person = candidate["person_id"]
            best_distance = candidate["distance"]

        elif (
            use_distance
            and candidate["ioa"] == best_ioa
            and candidate["distance"] < best_distance
        ):
            best_person = candidate["person_id"]
            best_distance = candidate["distance"]

    return best_person
        