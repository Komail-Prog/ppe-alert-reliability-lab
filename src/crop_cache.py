
from math import isclose
from src.track_state import TrackState, Status


def should_run_crop(
    state: TrackState,
    timestamp: float,
    full_status: Status,
    cooldown_seconds: float = 0.4
) -> bool:

    if full_status != "unknown":
        return False

    if state.last_crop_time is None:
        return True

    elapsed = timestamp - state.last_crop_time

    return elapsed >= cooldown_seconds or isclose(
    elapsed,
    cooldown_seconds,
    rel_tol=0.0,
    abs_tol=1e-9
    )


def update_crop_cache(
    state: TrackState,
    timestamp: float,
    result: Status
) -> None:

    state.last_crop_time = timestamp
    state.last_crop_result = result


def resolve_observation(
    full_status: Status,
    fresh_crop_result: Status | None = None
) -> Status:

    if full_status != "unknown":
        return full_status

    if fresh_crop_result is not None:
        return fresh_crop_result

    return "unknown"
