
from src.association import (
    association_candidates,
    select_person,
)
from src.track_state import Status


def associate_objects(
    persons,
    object_boxes,
    min_ioa=0.5
):
    assigned_persons = set()

    for box in object_boxes:

        candidates = association_candidates(
            box,
            persons,
            use_head=True
        )

        person_id = select_person(
            candidates,
            min_ioa=min_ioa,
            use_distance=True
        )

        if person_id is not None:
            assigned_persons.add(person_id)

    return assigned_persons


def classify_persons(
    persons,
    hardhats,
    no_hardhats,
    min_ioa=0.5
) -> dict[int, Status]:

    helmet_evidence = associate_objects(
        persons, hardhats, min_ioa
    )

    violation_evidence = associate_objects(
        persons, no_hardhats, min_ioa
    )

    statuses = {}

    for person in persons:

        person_id = person["person_id"]

        if person_id in violation_evidence:
            statuses[person_id] = "violation"

        elif person_id in helmet_evidence:
            statuses[person_id] = "compliant"

        else:
            statuses[person_id] = "unknown"

    return statuses
