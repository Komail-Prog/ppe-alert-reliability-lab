
import pytest

from src.track_state import TrackState
from src.crop_cache import (
    should_run_crop,
    update_crop_cache,
    resolve_observation,
)


def make_state(track_id=1):
    return TrackState(
        track_id=track_id,
        first_seen=0.0,
        last_seen=0.0
    )


def test_first_crop():
    state = make_state()

    assert should_run_crop(
        state, 0.0, "unknown"
    )


@pytest.mark.parametrize(
    "status", ["compliant", "violation"]
)
def test_skip_crop_when_full_status_known(status):
    state = make_state()

    assert not should_run_crop(
        state, 0.0, status
    )


def test_crop_before_cooldown():
    state = make_state()

    update_crop_cache(
        state, 0.0, "violation"
    )

    assert not should_run_crop(
        state, 0.2, "unknown"
    )


def test_crop_at_cooldown_boundary():
    state = make_state()

    update_crop_cache(
        state, 0.0, "violation"
    )

    assert should_run_crop(
        state, 0.4, "unknown"
    )


def test_crop_after_cooldown():
    state = make_state()

    update_crop_cache(
        state, 0.0, "violation"
    )

    assert should_run_crop(
        state, 0.8, "unknown"
    )


def test_floating_point_boundary():
    state = make_state()

    update_crop_cache(
        state, 1.0, "violation"
    )

    assert should_run_crop(
        state, 1.4, "unknown"
    )


def test_unknown_crop_still_respects_cooldown():
    state = make_state()

    update_crop_cache(
        state, 0.0, "unknown"
    )

    assert not should_run_crop(
        state, 0.2, "unknown"
    )


def test_update_crop_cache():
    state = make_state()

    update_crop_cache(
        state, 5.0, "violation"
    )

    assert state.last_crop_time == 5.0
    assert state.last_crop_result == "violation"

    update_crop_cache(
        state, 6.0, "compliant"
    )

    assert state.last_crop_time == 6.0
    assert state.last_crop_result == "compliant"


def test_independent_worker_cooldown():
    first = make_state(1)
    second = make_state(2)

    update_crop_cache(
        first, 0.0, "violation"
    )

    assert not should_run_crop(
        first, 0.2, "unknown"
    )

    assert should_run_crop(
        second, 0.2, "unknown"
    )


@pytest.mark.parametrize(
    "full_status, crop_status",
    [
        ("compliant", "violation"),
        ("violation", "compliant"),
    ]
)
def test_full_status_priority(full_status, crop_status):
    assert resolve_observation(
        full_status, crop_status
    ) == full_status


@pytest.mark.parametrize(
    "crop_status",
    ["compliant", "violation", "unknown"]
)
def test_use_fresh_crop_result(crop_status):
    assert resolve_observation(
        "unknown", crop_status
    ) == crop_status


def test_cached_result_is_not_fresh_evidence():
    state = make_state()

    update_crop_cache(
        state, 0.0, "violation"
    )

    assert not should_run_crop(
        state, 0.2, "unknown"
    )

    assert resolve_observation(
        "unknown", None
    ) == "unknown"
