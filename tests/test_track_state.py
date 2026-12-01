from src.track_state import TrackStateManager


def test_create_new_track():
    manager = TrackStateManager()

    state = manager.update(1, 10.0)

    assert state.track_id == 1
    assert state.first_seen == 10.0
    assert state.last_seen == 10.0


def test_update_existing_track():
    manager = TrackStateManager()

    first = manager.update(1, 10.0)
    second = manager.update(1, 12.0)

    assert first is second
    assert second.first_seen == 10.0
    assert second.last_seen == 12.0


def test_track_not_expired():
    manager = TrackStateManager(track_timeout=5.0)

    manager.update(1, 10.0)

    assert manager.get_expired_tracks(14.0) == []


def test_track_expired_at_boundary():
    manager = TrackStateManager(track_timeout=5.0)

    manager.update(1, 10.0)

    assert manager.get_expired_tracks(15.0) == [1]


def test_multiple_tracks():
    manager = TrackStateManager(track_timeout=5.0)

    manager.update(1, 18.0)
    manager.update(2, 14.0)
    manager.update(3, 19.0)
    manager.update(4, 15.0)

    assert manager.get_expired_tracks(20.0) == [2, 4]


def test_expiration_does_not_delete_track():
    manager = TrackStateManager(track_timeout=5.0)

    manager.update(1, 10.0)
    manager.get_expired_tracks(16.0)

    assert 1 in manager.tracks


def test_independent_track_history():
    manager = TrackStateManager()

    first = manager.update(1, 10.0)
    second = manager.update(2, 10.0)

    first.history.append((10.0, "violation"))

    assert len(second.history) == 0