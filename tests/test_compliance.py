from src.compliance import predict_compliance


PERSONS = [
    {
        "person_id": "P01",
        "bbox": [0, 0, 100, 200]
    }
]


def test_worn_helmet():
    results = predict_compliance(
        PERSONS,
        hardhats=[[30, 5, 70, 35]],
        no_hardhats=[],
        experiment="E01"
    )

    assert results["P01"]["status"] == "compliant"


def test_held_helmet():
    for experiment, expected in [
        ("B0", "unknown"),
        ("B1", "compliant"),
        ("E01", "violation"),
        ("E02", "violation")
    ]:
        results = predict_compliance(
            PERSONS,
            hardhats=[[60, 120, 90, 150]],
            no_hardhats=[],
            experiment=experiment
        )

        assert results["P01"]["status"] == expected


def test_direct_violation():
    results = predict_compliance(
        PERSONS,
        hardhats=[],
        no_hardhats=[[30, 5, 70, 35]],
        experiment="B0"
    )

    assert results["P01"]["status"] == "violation"


def test_no_detections():
    results = predict_compliance(
        PERSONS,
        hardhats=[],
        no_hardhats=[],
        experiment="E01"
    )

    assert results["P01"]["status"] == "violation"