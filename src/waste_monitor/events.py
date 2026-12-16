"""Small, model-independent event-fusion layer.

The vision model is not implemented yet. These types define the boundary it
will feed: one tracked object plus one nearby sensor reading becomes at most
one confirmed waste event.
"""

from dataclasses import dataclass
from typing import Literal

SensorSource = Literal["recorded", "simulated"]


@dataclass(frozen=True)
class TrackedObject:
    track_id: int
    label: str
    confidence: float
    timestamp_s: float

    def __post_init__(self) -> None:
        if not self.label:
            raise ValueError("label must not be empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")


@dataclass(frozen=True)
class SensorReading:
    timestamp_s: float
    weight_delta_g: float
    fill_level_pct: float
    source: SensorSource

    def __post_init__(self) -> None:
        if self.source not in ("recorded", "simulated"):
            raise ValueError("source must be 'recorded' or 'simulated'")
        if not 0.0 <= self.fill_level_pct <= 100.0:
            raise ValueError("fill_level_pct must be between 0 and 100")


@dataclass(frozen=True)
class WasteEvent:
    track_id: int
    label: str
    confidence: float
    timestamp_s: float
    weight_delta_g: float
    fill_level_pct: float
    sensor_source: SensorSource


class EventFuser:
    """Confirm tracked objects with nearby positive weight changes."""

    def __init__(self, *, min_weight_delta_g: float, max_time_gap_s: float) -> None:
        if min_weight_delta_g <= 0:
            raise ValueError("min_weight_delta_g must be positive")
        if max_time_gap_s < 0:
            raise ValueError("max_time_gap_s must not be negative")
        self.min_weight_delta_g = min_weight_delta_g
        self.max_time_gap_s = max_time_gap_s
        self._confirmed_track_ids: set[int] = set()

    def confirm(
        self, tracked: TrackedObject, reading: SensorReading
    ) -> WasteEvent | None:
        if tracked.track_id in self._confirmed_track_ids:
            return None
        if reading.weight_delta_g < self.min_weight_delta_g:
            return None
        if abs(reading.timestamp_s - tracked.timestamp_s) > self.max_time_gap_s:
            return None

        self._confirmed_track_ids.add(tracked.track_id)
        return WasteEvent(
            track_id=tracked.track_id,
            label=tracked.label,
            confidence=tracked.confidence,
            timestamp_s=reading.timestamp_s,
            weight_delta_g=reading.weight_delta_g,
            fill_level_pct=reading.fill_level_pct,
            sensor_source=reading.source,
        )
