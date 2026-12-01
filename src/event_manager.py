
from dataclasses import dataclass
from typing import Literal

from src.track_state import TrackState
from src.temporal_validation import confirm_status


EndReason = Literal[
    "compliance_restored",
    "track_lost",
    "stream_ended"
]

EventAction = Literal["opened", "closed"]


@dataclass
class ViolationEvent:
    event_id: int
    track_id: int
    start_time: float

    end_time: float | None = None
    end_reason: EndReason | None = None


class EventManager:

    def __init__(
        self,
        violation_window: float = 2.0,
        violation_threshold: float = 0.8,
        recovery_window: float = 3.0,
        recovery_threshold: float = 0.8
    ):
        self.violation_window = violation_window
        self.violation_threshold = violation_threshold

        self.recovery_window = recovery_window
        self.recovery_threshold = recovery_threshold

        self.active_events: dict[int, ViolationEvent] = {}
        self.completed_events: list[ViolationEvent] = []

        self.next_event_id = 1

    def update(
        self,
        state: TrackState,
        timestamp: float
    ) -> tuple[EventAction, ViolationEvent] | None:

        track_id = state.track_id

        if track_id not in self.active_events:

            confirmed = confirm_status(
                state,
                timestamp,
                target_status="violation",
                window_seconds=self.violation_window,
                threshold=self.violation_threshold
            )

            if confirmed:

                event = ViolationEvent(
                    event_id=self.next_event_id,
                    track_id=track_id,
                    start_time=timestamp
                )

                self.next_event_id += 1
                self.active_events[track_id] = event

                state.history.clear()

                return "opened", event

        else:

            recovered = confirm_status(
                state,
                timestamp,
                target_status="compliant",
                window_seconds=self.recovery_window,
                threshold=self.recovery_threshold
            )

            if recovered:

                event = self.close_event(
                    track_id,
                    timestamp,
                    reason="compliance_restored"
                )

                state.history.clear()

                return "closed", event

        return None

    def close_event(
        self,
        track_id: int,
        timestamp: float,
        reason: EndReason
    ) -> ViolationEvent | None:

        event = self.active_events.pop(
            track_id, None
        )

        if event is None:
            return None

        event.end_time = timestamp
        event.end_reason = reason

        self.completed_events.append(event)

        return event
