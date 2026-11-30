import unittest
from unittest.mock import patch

import pandas as pd

from courier_model import recent_productivity as rp


class RecentProductivityTests(unittest.TestCase):
    def test_preserves_peak_and_zero_hours_within_one_segment(self):
        hourly = pd.DataFrame(
            {
                "location_id": ["1"] * 3,
                "date": ["2026-11-23"] * 3,
                "hour": [18, 19, 20],
                "vehicle_type": ["bike"] * 3,
                "time_segment": ["dinner"] * 3,
                "slots_needed": [2] * 3,
                "predicted_orders": [2.0, 8.0, 0.0],
            }
        )
        table = pd.DataFrame(
            [{"location_id": "1", "vehicle_type": "bike", "day_type": "weekday",
              "time_segment": "dinner", "productivity": 2.0}]
        )
        original = hourly.copy(deep=True)
        with patch.object(rp, "SLOT_CEIL_TOLERANCE", 0.7):
            result, audit = rp.apply_recent_productivity(hourly, table)
        self.assertEqual(result["slots_needed"].tolist(), [1, 4, 0])
        self.assertEqual(result["predicted_orders"].tolist(), [2.0, 8.0, 0.0])
        self.assertEqual(result["slots_needed_model"].tolist(), [2, 2, 2])
        self.assertEqual(int(audit["slot_hours_after"].sum()), 5)
        pd.testing.assert_frame_equal(hourly, original)

    def test_keeps_model_slots_when_segment_productivity_is_missing(self):
        hourly = pd.DataFrame(
            {"location_id": ["1", "1"], "date": ["2026-11-28"] * 2,
             "hour": [18, 19], "vehicle_type": ["auto", "bike"],
             "time_segment": ["dinner"] * 2, "slots_needed": [3, 2],
             "predicted_orders": [8.0, 2.0]}
        )
        table = pd.DataFrame(
            [{"location_id": "1", "vehicle_type": "bike", "day_type": "weekend",
              "time_segment": "dinner", "productivity": 2.0}]
        )
        with patch.object(rp, "SLOT_CEIL_TOLERANCE", 0.7):
            result, _ = rp.apply_recent_productivity(hourly, table)
        self.assertEqual(result["slots_needed"].tolist(), [3, 1])

    def test_slots_follow_forecast_orders_over_recent_productivity(self):
        dates = pd.date_range("2026-09-01", periods=4)  # Tue..Fri, all weekdays
        hour_segments = pd.DataFrame(
            {"location_id": ["1", "1"], "hour": [12, 13], "time_segment": ["lunch", "lunch"]}
        )
        orders = pd.DataFrame(
            [
                {"location_id": "1", "date": d, "hour": h, "vehicle_type": "auto", "orders": 4}
                for d in dates for h in (12, 13)
            ]
        )
        couriers = pd.DataFrame(
            [
                {"location_id": "1", "date": d, "hour": h, "vehicle_type": "auto", "couriers": 2}
                for d in dates for h in (12, 13)
            ]
        )
        old_min = rp.MIN_COURIER_HOURS
        rp.MIN_COURIER_HOURS = 1
        try:
            table = rp.build_productivity_table(orders, couriers, hour_segments, dates)
            # 4 orders per courier-hour pair of 2 couriers -> productivity 2 orders/courier/hour
            self.assertAlmostEqual(float(table["productivity"].iloc[0]), 2.0, places=3)
            hourly = pd.DataFrame(
                [
                    {"location_id": "1", "date": "2026-09-08", "hour": h,
                     "vehicle_type": "auto", "time_segment": "lunch",
                     "slots_needed": 1, "predicted_orders": 8.0}
                    for h in (12, 13)
                ]
            )
            result, _ = rp.apply_recent_productivity(hourly, table)
        finally:
            rp.MIN_COURIER_HOURS = old_min
        # 8 orders / 2 per courier = 4 couriers
        self.assertEqual(result["slots_needed"].tolist(), [4, 4])
        self.assertEqual(result["slots_needed_model"].tolist(), [1, 1])


if __name__ == "__main__":
    unittest.main()
