
from src.track_state import TrackState
from src.temporal_validation import (
    record_observation,
    get_known_observations,
    calculate_status_ratio,
    confirm_status,
)


def make_state(observations):
    state = TrackState(
        track_id=1,
        first_seen=0.0,
        last_seen=0.0
    )

    for timestamp, status in observations:
        record_observation(state, timestamp, status)

    return state


def test_remove_expired_observations():
    state = make_state([
        (0.0, "violation"),
        (1.0, "violation"),
        (4.0, "compliant"),
    ])

    assert list(state.history) == [
        (1.0, "violation"),
        (4.0, "compliant"),
    ]


def test_filter_known_observations():
    state = make_state([
        (0.0, "violation"),
        (1.0, "violation"),
        (1.5, "unknown"),
        (2.0, "compliant"),
        (3.0, "violation"),
    ])

    observations = get_known_observations(
        state, 3.0, 2.0
    )

    assert observations == [
        (1.0, "violation"),
        (2.0, "compliant"),
        (3.0, "violation"),
    ]


def test_empty_observations():
    assert calculate_status_ratio(
        [], "violation"
    ) == 0.0


def test_status_ratio():
    observations = [
        (0.0, "violation"),
        (0.5, "violation"),
        (1.0, "compliant"),
        (1.5, "violation"),
        (2.0, "violation"),
    ]

    assert calculate_status_ratio(
        observations, "violation"
    ) == 0.8

    assert calculate_status_ratio(
        observations, "compliant"
    ) == 0.2


def test_confirm_violation():
    state = make_state([
        (0.0, "violation"),
        (0.5, "violation"),
        (1.0, "compliant"),
        (1.5, "violation"),
        (2.0, "violation"),
    ])

    assert confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_insufficient_temporal_span():
    state = make_state([
        (1.6, "violation"),
        (1.7, "violation"),
        (1.8, "violation"),
        (1.9, "violation"),
        (2.0, "violation"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_insufficient_known_observations():
    state = make_state([
        (0.0, "violation"),
        (0.5, "unknown"),
        (1.0, "unknown"),
        (1.5, "unknown"),
        (2.0, "violation"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_excessive_observation_gap():
    state = make_state([
        (0.0, "violation"),
        (0.25, "violation"),
        (0.5, "violation"),
        (1.75, "violation"),
        (2.0, "violation"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_below_violation_threshold():
    state = make_state([
        (0.0, "violation"),
        (0.5, "compliant"),
        (1.0, "violation"),
        (1.5, "compliant"),
        (2.0, "violation"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_latest_observation_unknown():
    state = make_state([
        (0.0, "violation"),
        (0.5, "violation"),
        (1.0, "violation"),
        (1.5, "violation"),
        (1.75, "violation"),
        (2.0, "unknown"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_latest_observation_compliant():
    state = make_state([
        (0.0, "violation"),
        (0.5, "violation"),
        (1.0, "violation"),
        (1.5, "violation"),
        (2.0, "compliant"),
    ])

    assert not confirm_status(
        state, 2.0, "violation", 2.0
    )


def test_confirm_recovery():
    state = make_state([
        (0.0, "compliant"),
        (0.75, "compliant"),
        (1.5, "violation"),
        (2.25, "compliant"),
        (3.0, "compliant"),
    ])

    assert confirm_status(
        state, 3.0, "compliant", 3.0
    )


def test_stale_observations():
    state = make_state([
        (0.0, "violation"),
        (0.5, "violation"),
        (1.0, "violation"),
        (1.5, "violation"),
        (2.0, "violation"),
    ])

    assert not confirm_status(
        state, 2.1, "violation", 2.0
    )
