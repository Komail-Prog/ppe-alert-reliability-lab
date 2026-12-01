
from src.track_state import TrackState, Status


def record_observation(
    state: TrackState,
    timestamp: float,
    status: Status,
    retention_seconds: float = 3.0
) -> None:

    state.current_status = status
    state.history.append((timestamp, status))

    cutoff = timestamp - retention_seconds

    while state.history and state.history[0][0] < cutoff:
        state.history.popleft()


def get_known_observations(
    state: TrackState,
    timestamp: float,
    window_seconds: float
) -> list[tuple[float, Status]]:

    cutoff = timestamp - window_seconds

    return [
        (t, status)
        for t, status in state.history
        if cutoff <= t <= timestamp
        and status != "unknown"
    ]


def calculate_status_ratio(
    observations: list[tuple[float, Status]],
    target_status: Status
) -> float:

    if not observations:
        return 0.0

    count = 0

    for timestamp, status in observations:
        if status == target_status:
            count += 1

    return count / len(observations)

def confirm_status(
    state: TrackState,
    timestamp: float,
    target_status: Status,
    window_seconds: float,
    threshold: float = 0.8,
    min_observations: int = 5,
    min_span_ratio: float = 0.8,
    max_gap_seconds: float = 1.0
) -> bool:

    observations = get_known_observations(
        state,
        timestamp,
        window_seconds
    )

    if len(observations) < min_observations:
        return False

    if observations[-1] != (timestamp, target_status):
        return False

    first_time = observations[0][0]
    last_time = observations[-1][0]

    observed_span = last_time - first_time
    required_span = window_seconds * min_span_ratio

    if observed_span < required_span:
        return False

    for previous, current in zip(
        observations,
        observations[1:]
    ):
        gap = current[0] - previous[0]

        if gap > max_gap_seconds:
            return False

    ratio = calculate_status_ratio(
        observations,
        target_status
    )

    return ratio >= threshold
