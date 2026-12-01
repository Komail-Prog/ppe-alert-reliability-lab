import pytest

from src.association import (
    select_person,
    ioa,
    head_region,
    association_candidates
)


def candidate(person_id, ioa, distance):
    return {
        "person_id": person_id,
        "ioa": ioa,
        "distance": distance
    }


def test_empty_candidates():
    assert select_person([]) is None


def test_below_threshold():
    candidates = [
        candidate("P01", 0.3, 10),
        candidate("P02", 0.4, 20)
    ]
    assert select_person(candidates) is None


def test_highest_ioa():
    candidates = [
        candidate("P01", 0.6, 10),
        candidate("P02", 0.9, 50)
    ]
    assert select_person(candidates) == "P02"


def test_tie_without_distance():
    candidates = [
        candidate("P01", 1.0, 50),
        candidate("P02", 1.0, 20)
    ]
    assert select_person(candidates) == "P01"


def test_tie_with_distance():
    candidates = [
        candidate("P01", 1.0, 50),
        candidate("P02", 1.0, 20)
    ]
    assert select_person(
        candidates, use_distance=True
    ) == "P02"


def test_keep_closest_candidate():
    candidates = [
        candidate("P01", 1.0, 20),
        candidate("P02", 1.0, 50)
    ]
    assert select_person(
        candidates, use_distance=True
    ) == "P01"


def test_complete_tie():
    candidates = [
        candidate("P01", 1.0, 20),
        candidate("P02", 1.0, 20)
    ]
    assert select_person(
        candidates, use_distance=True
    ) == "P01"


def test_ioa_priority_over_distance():
    candidates = [
        candidate("P01", 0.9, 50),
        candidate("P02", 0.8, 10)
    ]
    assert select_person(
        candidates, use_distance=True
    ) == "P01"


def test_exact_threshold():
    candidates = [candidate("P01", 0.5, 20)]
    assert select_person(candidates) == "P01"


def test_ioa_full_containment():
    assert ioa(
        [30, 10, 70, 40],
        [0, 0, 100, 200]
    ) == pytest.approx(1.0)


def test_head_region():
    assert head_region(
        [0, 0, 100, 200]
    ) == [0, 0, 100, 50]


def test_held_helmet():
    persons = [
        {
            "person_id": "P01",
            "bbox": [0, 0, 100, 200]
        }
    ]

    helmet = [60, 120, 90, 150]

    basic = association_candidates(
        helmet, persons, use_head=False
    )

    improved = association_candidates(
        helmet, persons, use_head=True
    )

    assert select_person(basic) == "P01"
    assert select_person(improved) is None