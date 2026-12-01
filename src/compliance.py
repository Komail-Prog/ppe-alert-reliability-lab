from src.association import (
    association_candidates,
    select_person
)


def predict_compliance(
    persons,
    hardhats,
    no_hardhats,
    experiment="B1",
    min_ioa=0.5
):
    if experiment not in ("B0", "B1", "E01", "E02"):
        raise ValueError("Invalid experiment")

    direct = experiment == "B0"
    use_head = experiment in ("E01", "E02")
    use_distance = experiment == "E02"

    objects = no_hardhats if direct else hardhats

    results = {
        person["person_id"]: {
            "status": "unknown" if direct else "violation",
            "associated_objects": []
        }
        for person in persons
    }

    for object_id, object_box in enumerate(objects):

        candidates = association_candidates(
            object_box,
            persons,
            use_head=use_head
        )

        person_id = select_person(
            candidates,
            min_ioa=min_ioa,
            use_distance=use_distance
        )

        if person_id is None:
            continue

        results[person_id]["associated_objects"].append(
            object_id
        )

        results[person_id]["status"] = (
            "violation" if direct else "compliant"
        )

    return results