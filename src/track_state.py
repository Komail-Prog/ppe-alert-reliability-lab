from dataclasses import dataclass, field
from collections import deque
from typing import Literal


Status = Literal["compliant", "violation", "unknown"]


@dataclass
class TrackState:
    track_id: int
    first_seen: float
    last_seen: float

    current_status: Status = "unknown"

    history: deque[tuple[float, Status]] = field(
        default_factory=deque
    )

    last_crop_time: float | None = None
    last_crop_result: Status | None = None

class TrackStateManager:
    def __init__(self, track_timeout: float = 5.0):
        self.tracks: dict[int, TrackState] = {}
        self.track_timeout = track_timeout

    def update(
        self,
        track_id: int,
        timestamp: float
    ) -> TrackState:

        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState(
                track_id=track_id,
                first_seen=timestamp,
                last_seen=timestamp
            )
        else:
            self.tracks[track_id].last_seen = timestamp

        return self.tracks[track_id]
    
    def get_expired_tracks(
    self,
    timestamp: float
    ) -> list[int]:

        expired_tracks = []

        for track_id, state in self.tracks.items():

            elapsed = timestamp - state.last_seen

            if elapsed >= self.track_timeout:
                expired_tracks.append(track_id)

        return expired_tracks

