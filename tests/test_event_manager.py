
from src.track_state import TrackState
from src.temporal_validation import record_observation
from src.event_manager import EventManager


def make_state(track_id=1):
    return TrackState(
        track_id=track_id,
        first_seen=0.0,
        last_seen=0.0
    )


def feed_observations(manager, state, observations):
    actions = []

    for timestamp, status in observations:
        state.last_seen = timestamp

        record_observation(
            state, timestamp, status
        )

        action = manager.update(state, timestamp)

        if action is not None:
            actions.append(action)

    return actions


def open_violation(manager, state):
    return feed_observations(
        manager,
        state,
        [
            (0.0, "violation"),
            (0.5, "violation"),
            (1.0, "violation"),
            (1.5, "violation"),
            (2.0, "violation"),
        ]
    )


def recover_worker(manager, state):
    return feed_observations(
        manager,
        state,
        [
            (3.0, "compliant"),
            (3.75, "compliant"),
            (4.5, "compliant"),
            (5.25, "compliant"),
            (6.0, "compliant"),
        ]
    )


def test_transient_violation():
    manager = EventManager()
    state = make_state()

    actions = feed_observations(
        manager, state,
        [(0.0, "violation")]
    )

    assert actions == []
    assert manager.active_events == {}


def test_open_confirmed_violation():
    manager = EventManager()
    state = make_state()

    actions = open_violation(manager, state)

    assert len(actions) == 1
    assert actions[0][0] == "opened"
    assert 1 in manager.active_events
    assert manager.active_events[1].start_time == 2.0


def test_no_duplicate_alerts():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    actions = feed_observations(
        manager, state,
        [
            (3.0, "violation"),
            (4.0, "violation"),
            (5.0, "violation"),
            (6.0, "violation"),
            (7.0, "violation"),
        ]
    )

    assert actions == []
    assert len(manager.active_events) == 1
    assert manager.next_event_id == 2


def test_short_recovery_does_not_close_event():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    actions = feed_observations(
        manager, state,
        [
            (3.0, "compliant"),
            (3.25, "compliant"),
            (3.5, "compliant"),
            (3.75, "compliant"),
            (4.0, "compliant"),
            (4.5, "violation"),
        ]
    )

    assert actions == []
    assert 1 in manager.active_events


def test_confirmed_recovery_closes_event():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    actions = recover_worker(manager, state)

    assert len(actions) == 1
    assert actions[0][0] == "closed"
    assert manager.active_events == {}

    event = manager.completed_events[0]

    assert event.end_time == 6.0
    assert event.end_reason == "compliance_restored"


def test_unknown_does_not_close_event():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    actions = feed_observations(
        manager, state,
        [
            (3.0, "unknown"),
            (4.0, "unknown"),
            (5.0, "unknown"),
            (6.0, "unknown"),
            (7.0, "unknown"),
        ]
    )

    assert actions == []
    assert 1 in manager.active_events


def test_new_violation_after_recovery():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)
    recover_worker(manager, state)

    actions = feed_observations(
        manager, state,
        [
            (7.0, "violation"),
            (7.5, "violation"),
            (8.0, "violation"),
            (8.5, "violation"),
            (9.0, "violation"),
        ]
    )

    assert len(actions) == 1
    assert actions[0][0] == "opened"
    assert manager.active_events[1].event_id == 2
    assert len(manager.completed_events) == 1


def test_close_event_on_track_loss():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    event = manager.close_event(
        1, 7.0, reason="track_lost"
    )

    assert event.end_reason == "track_lost"
    assert event.end_time == 7.0
    assert manager.active_events == {}


def test_close_event_on_stream_end():
    manager = EventManager()
    state = make_state()

    open_violation(manager, state)

    event = manager.close_event(
        1, 10.0, reason="stream_ended"
    )

    assert event.end_reason == "stream_ended"
    assert event.end_time == 10.0
    assert manager.active_events == {}


def test_multiple_workers():
    manager = EventManager()

    first = make_state(1)
    second = make_state(2)

    open_violation(manager, first)
    open_violation(manager, second)

    assert len(manager.active_events) == 2

    recover_worker(manager, first)

    assert 1 not in manager.active_events
    assert 2 in manager.active_events


def test_close_nonexistent_event():
    manager = EventManager()

    event = manager.close_event(
        1, 10.0, reason="track_lost"
    )

    assert event is None
    assert manager.completed_events == []
