import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from courier_model import delivery_duration_report
from courier_model import main as courier_main
from courier_model.partner_grouping import load_partner_grouping


class DeliveryCapacityTests(unittest.TestCase):
    def test_recent_duration_uses_raw_partner_orders_and_known_completions(self):
        start = pd.Timestamp("2026-10-19", tz="Europe/Moscow")
        finish = pd.Timestamp("2026-11-16", tz="Europe/Moscow")
        delivered = pd.Timestamp("2026-11-09 12:00", tz="Europe/Moscow")
        starts = [delivered, delivered, start - pd.Timedelta(minutes=10),
                  finish - pd.Timedelta(minutes=5), delivered, delivered]
        ends = [delivered + pd.Timedelta(minutes=10), delivered + pd.Timedelta(minutes=30),
                start + pd.Timedelta(minutes=10), finish + pd.Timedelta(minutes=5),
                delivered - pd.Timedelta(minutes=5), delivered + pd.Timedelta(minutes=400)]
        raw = pd.DataFrame({
            "location_id": [482, 69, 69, 69, 69, 69],
            "vehicle": [3, 0, 1, 1, 1, 1],
            "delivering_at": [date.value // 1_000_000 for date in starts],
            "finished_at": [date.value // 1_000_000 for date in ends],
        })
        reports = delivery_duration_report.build_recent_duration_reports(
            raw, start, finish, load_partner_grouping(), {"69": "mega"},
        )
        segment = reports["delivery_duration_by_planning_time_segment"]
        self.assertEqual(len(segment), 1)
        self.assertEqual(segment.planning_location_id.iloc[0], "69")
        self.assertEqual(segment.vehicle_type.iloc[0], "bike")
        self.assertEqual(segment.orders_count.iloc[0], 2)
        self.assertAlmostEqual(segment.p80_minutes.iloc[0], 26.0)
        hourly = reports["delivery_duration_by_planning_hour"]
        self.assertEqual(hourly.delivery_hour.iloc[0], 12)
        self.assertAlmostEqual(hourly.p70_minutes.iloc[0], 24.0)
        quality = dict(reports["delivery_duration_data_quality"][["metric", "value"]].values)
        self.assertEqual(quality["unfinished_at_cutoff"], 1)
        self.assertEqual(quality["history_finish"], str(finish))

    def test_empty_recent_duration_history_keeps_reports_usable(self):
        start = pd.Timestamp("2026-10-19", tz="Europe/Moscow")
        raw = pd.DataFrame(columns=["location_id", "vehicle", "delivering_at", "finished_at"])
        reports = delivery_duration_report.build_recent_duration_reports(
            raw, start, start + pd.Timedelta(days=28), load_partner_grouping(), {},
        )
        segment = reports["delivery_duration_by_planning_time_segment"]
        self.assertTrue(segment.empty)
        self.assertIn("p80_minutes", segment.columns)
        self.assertTrue(all(frame.empty for frame in courier_main.build_cycle_time_tables(segment)))

    def test_cycle_time_wins_before_single_safety_rounding(self):
        with patch.object(courier_main, "SAFETY_BUFFER", 1.15):
            (
                history_raw,
                cycle_raw,
                selected_raw,
                selected_source,
                auto_slots,
                bike_slots,
            ) = courier_main.select_slot_demand(
                auto_orders=8.0,
                bike_orders=0.0,
                slot_capacity={
                    courier_main.AUTO: 4.0,
                    courier_main.BIKE: 2.0,
                },
                cycle_minutes={
                    courier_main.AUTO: 30.0,
                    courier_main.BIKE: 30.0,
                },
                window_hours=2.0,
            )

        self.assertEqual(history_raw[courier_main.AUTO], 2.0)
        self.assertEqual(cycle_raw[courier_main.AUTO], 4.0)
        self.assertEqual(selected_raw[courier_main.AUTO], 4.0)
        self.assertEqual(selected_source[courier_main.AUTO], "cycle_time")
        self.assertEqual(auto_slots, 5)
        self.assertEqual(bike_slots, 0)

    def test_history_wins_when_it_is_more_conservative(self):
        result = courier_main.select_slot_demand(
            auto_orders=6.0,
            bike_orders=0.0,
            slot_capacity={
                courier_main.AUTO: 1.5,
                courier_main.BIKE: 1.0,
            },
            cycle_minutes={
                courier_main.AUTO: 10.0,
                courier_main.BIKE: 10.0,
            },
            window_hours=3.0,
        )
        self.assertEqual(result[3][courier_main.AUTO], "history")
        self.assertEqual(result[2][courier_main.AUTO], 4.0)

    def test_planning_percentile_is_computed_from_raw_grouped_orders(self):
        rows = pd.DataFrame(
            [
                {
                    "planning_location_id": "20",
                    "planning_location_name": "Donor",
                    "segment": "high",
                    "time_segment": "lunch",
                    "vehicle_type": "auto",
                    "duration_minutes": 10.0,
                },
                {
                    "planning_location_id": "20",
                    "planning_location_name": "Donor",
                    "segment": "high",
                    "time_segment": "lunch",
                    "vehicle_type": "auto",
                    "duration_minutes": 30.0,
                },
            ]
        )
        report = delivery_duration_report.build_planning_time_segment_report(rows)
        self.assertEqual(report.iloc[0]["orders_count"], 2)
        self.assertAlmostEqual(report.iloc[0]["p80_minutes"], 26.0)

    def test_sparse_location_falls_back_to_segment_cycle_time(self):
        duration = pd.DataFrame(
            [
                {
                    "planning_location_id": "1",
                    "segment": "high",
                    "time_segment": "lunch",
                    "vehicle_type": "auto",
                    "orders_count": 10,
                    "p80_minutes": 20,
                },
                {
                    "planning_location_id": "2",
                    "segment": "high",
                    "time_segment": "lunch",
                    "vehicle_type": "auto",
                    "orders_count": 50,
                    "p80_minutes": 30,
                },
            ]
        )
        location, segment, time_segment, global_vehicle = (
            courier_main.build_cycle_time_tables(duration)
        )
        row = {
            "location_id": "1",
            "segment": "high",
            "time_segment": "lunch",
        }
        value = courier_main.lookup_cycle_time(
            row,
            "auto",
            courier_main.make_duration_lookup(
                location,
                [
                    "planning_location_id",
                    "segment",
                    "time_segment",
                    "vehicle_type",
                ],
            ),
            courier_main.make_duration_lookup(
                segment,
                ["segment", "time_segment", "vehicle_type"],
            ),
            courier_main.make_duration_lookup(
                time_segment,
                ["time_segment", "vehicle_type"],
            ),
            courier_main.make_duration_lookup(
                global_vehicle,
                ["vehicle_type"],
            ),
        )
        self.assertEqual(value[2], "segment_cycle_time")
        self.assertAlmostEqual(value[0], (10 * 20 + 50 * 30) / 60)

    def test_schedule_vehicle_share_uses_courier_hours_for_mixed_location(self):
        schedule = pd.DataFrame(
            [
                {
                    "location_id": "1",
                    "vehicle_type": "auto",
                    "schedule_start_dt": pd.Timestamp("2026-01-01 08:00"),
                    "schedule_finish_dt": pd.Timestamp("2026-01-01 18:00"),
                    "location_allocation": 1.0,
                },
                {
                    "location_id": "1",
                    "vehicle_type": "bike",
                    "schedule_start_dt": pd.Timestamp("2026-01-01 08:00"),
                    "schedule_finish_dt": pd.Timestamp("2026-01-01 10:00"),
                    "location_allocation": 1.0,
                },
            ]
        )
        with patch.object(courier_main, "SCHEDULE_SHARE_PRIOR_HOURS", 0):
            shares = courier_main.build_schedule_vehicle_share_lookup(schedule)
        self.assertAlmostEqual(shares["1"]["auto"], 10 / 12)
        self.assertAlmostEqual(shares["1"]["bike"], 2 / 12)

    def test_joint_daily_rounding_conserves_daily_buffered_workload(self):
        rows = pd.DataFrame(
            [
                {
                    "location_id": "1",
                    "segment_datetime": pd.Timestamp(f"2026-01-01 {hour:02d}:00"),
                    "auto_selected_raw_slots": 0.2,
                    "bike_selected_raw_slots": 0.0,
                    "auto_slots_needed": 1,
                    "bike_slots_needed": 0,
                    "total_slots_needed": 1,
                    "auto_couriers_needed": 1,
                    "bike_couriers_needed": 0,
                    "total_couriers_needed": 1,
                }
                for hour in [0, 6, 12, 18]
            ]
        )
        with (
            patch.object(courier_main, "CALIBRATED_SAFETY_BUFFER", 1.0),
            patch.object(courier_main, "JOINT_DAILY_ROUNDING", True),
        ):
            rounded = courier_main.apply_joint_daily_rounding(rows)

        self.assertEqual(rounded["total_slots_needed"].sum(), 1)
        self.assertEqual(rounded["auto_slots_needed"].sum(), 1)
        self.assertTrue(
            np.array_equal(
                rounded["total_slots_needed"].to_numpy(),
                np.array([1, 0, 0, 0]),
            )
        )

    def test_suppress_slots_without_recent_schedule(self):
        forecast = pd.DataFrame(
            [
                {
                    "location_id": "1",
                    "auto_slots_needed": 2,
                    "bike_slots_needed": 1,
                    "total_slots_needed": 3,
                    "auto_couriers_needed": 2,
                    "bike_couriers_needed": 1,
                    "total_couriers_needed": 3,
                    "baseline_auto_slots_needed": 2,
                    "baseline_bike_slots_needed": 1,
                    "baseline_total_slots_needed": 3,
                    "orders_prediction": 10.0,
                },
                {
                    "location_id": "2",
                    "auto_slots_needed": 4,
                    "bike_slots_needed": 0,
                    "total_slots_needed": 4,
                    "auto_couriers_needed": 4,
                    "bike_couriers_needed": 0,
                    "total_couriers_needed": 4,
                    "baseline_auto_slots_needed": 4,
                    "baseline_bike_slots_needed": 0,
                    "baseline_total_slots_needed": 4,
                    "orders_prediction": 20.0,
                },
            ]
        )
        with patch.object(courier_main, "SUPPRESS_SLOTS_WITHOUT_RECENT_SCHEDULE", True):
            result = courier_main.suppress_slots_without_recent_schedule(
                forecast,
                {"1"},
            )
        active = result[result["location_id"] == "1"].iloc[0]
        suppressed = result[result["location_id"] == "2"].iloc[0]
        self.assertEqual(active["total_slots_needed"], 3)
        self.assertFalse(active["slots_suppressed"])
        self.assertEqual(suppressed["total_slots_needed"], 0)
        self.assertTrue(suppressed["slots_suppressed"])
        self.assertEqual(suppressed["slot_suppression_reason"], "no_recent_schedule")
        self.assertEqual(suppressed["orders_prediction"], 20.0)

    def test_minimum_base_courier_covers_all_segments_but_not_suppressed_location(self):
        forecast = pd.DataFrame(
            [
                {
                    "location_id": location_id,
                    "segment_datetime": pd.Timestamp(
                        f"2026-09-14 {hour:02d}:00"
                    ),
                    "auto_order_prediction": 0.0,
                    "bike_order_prediction": bike_orders,
                    "auto_slots_needed": 0,
                    "bike_slots_needed": bike_slots,
                    "total_slots_needed": bike_slots,
                    "auto_couriers_needed": 0,
                    "bike_couriers_needed": bike_slots,
                    "total_couriers_needed": bike_slots,
                    "baseline_auto_slots_needed": 0,
                    "baseline_bike_slots_needed": bike_slots,
                    "baseline_total_slots_needed": bike_slots,
                    "slots_suppressed": location_id == "2",
                }
                for location_id in ["1", "2"]
                for hour, bike_orders, bike_slots in [
                    (6, 6.0, 0),
                    (12, 10.0, 1),
                    (18, 5.0, 1),
                ]
            ]
        )
        with patch.object(
            courier_main,
            "MINIMUM_BASE_COURIER_FOR_ACTIVE_LOCATIONS",
            True,
        ):
            result = courier_main.ensure_minimum_base_courier(forecast)

        active = result[result["location_id"] == "1"]
        suppressed = result[result["location_id"] == "2"]
        self.assertTrue((active["bike_slots_needed"] >= 1).all())
        self.assertEqual(active["base_courier_vehicle"].unique().tolist(), ["bike"])
        self.assertEqual(active["minimum_base_courier_added"].sum(), 1)
        self.assertTrue((suppressed["total_slots_needed"] == 0).all())
        self.assertTrue((suppressed["base_courier_vehicle"] == "").all())


if __name__ == "__main__":
    unittest.main()
