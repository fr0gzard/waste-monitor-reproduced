import unittest

from waste_monitor import EventFuser, SensorReading, TrackedObject


class EventFuserTests(unittest.TestCase):
    def setUp(self) -> None:
        self.fuser = EventFuser(min_weight_delta_g=5.0, max_time_gap_s=2.0)
        self.tracked = TrackedObject(
            track_id=7, label="example", confidence=0.9, timestamp_s=10.0
        )

    def test_confirms_nearby_weight_change_once(self) -> None:
        reading = SensorReading(
            timestamp_s=11.0,
            weight_delta_g=25.0,
            fill_level_pct=40.0,
            source="simulated",
        )

        event = self.fuser.confirm(self.tracked, reading)

        self.assertIsNotNone(event)
        self.assertEqual(event.sensor_source, "simulated")
        self.assertIsNone(self.fuser.confirm(self.tracked, reading))

    def test_rejects_small_or_late_weight_change(self) -> None:
        small = SensorReading(10.5, 2.0, 40.0, "simulated")
        late = SensorReading(15.0, 25.0, 40.0, "simulated")

        self.assertIsNone(self.fuser.confirm(self.tracked, small))
        self.assertIsNone(self.fuser.confirm(self.tracked, late))

    def test_rejects_invalid_fill_level(self) -> None:
        with self.assertRaises(ValueError):
            SensorReading(10.0, 25.0, 101.0, "recorded")


if __name__ == "__main__":
    unittest.main()
