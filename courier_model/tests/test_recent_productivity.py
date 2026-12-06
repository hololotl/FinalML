import unittest
from unittest.mock import patch

import pandas as pd

from courier_model import recent_productivity as rp


class RecentProductivityTests(unittest.TestCase):
    def productivity_fixture(self):
        dates = pd.date_range("2026-11-02", periods=3)
        orders = pd.DataFrame([
            {"location_id": "1", "date": day, "hour": 12, "vehicle_type": "bike", "orders": 4}
            for day in dates
        ])
        couriers = orders.drop(columns="orders").assign(couriers=2)
        segments = pd.DataFrame({"location_id": ["1", "1", "2"], "hour": [12, 13, 12], "time_segment": ["lunch"] * 3})
        return orders, couriers, segments, dates

    def test_productivity_matches_date_hour_location_and_vehicle_before_aggregation(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        extras = [
            {"date": pd.Timestamp("2026-11-05")}, {"hour": 13},
            {"vehicle_type": "auto"}, {"location_id": "2"},
        ]
        for changed in extras:
            with self.subTest(changed=changed):
                extra = {**orders.iloc[0].to_dict(), "orders": 100, **changed}
                source = pd.concat([orders, pd.DataFrame([extra])], ignore_index=True)
                before = source.copy(deep=True)
                table = rp.build_productivity_table(source, couriers, segments, pd.date_range("2026-11-02", periods=4))
                own = table.query("location_id == '1' and vehicle_type == 'bike'").iloc[0]
                self.assertEqual(own.orders, 12)
                self.assertEqual(own.courier_hours, 6)
                self.assertAlmostEqual(own.productivity, 2)
                self.assertEqual(table.orders_without_staffing.sum(), 100)
                pd.testing.assert_frame_equal(source, before)

    def test_staffed_hours_with_no_orders_reduce_productivity(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        couriers = pd.concat([couriers, couriers.assign(hour=13)], ignore_index=True)
        table = rp.build_productivity_table(orders, couriers, segments, dates)
        row = table.iloc[0]
        self.assertEqual(row.orders, 12)
        self.assertEqual(row.courier_hours, 12)
        self.assertEqual(row.observed_hour_cells, 6)
        self.assertAlmostEqual(row.productivity, 1)

    def test_a_single_weekend_uses_clean_all_days_estimate(self):
        orders, couriers, segments, _ = self.productivity_fixture()
        sunday = pd.Timestamp("2026-11-08")
        orders = pd.concat([orders, orders.iloc[[0]].assign(date=sunday, orders=20)], ignore_index=True)
        couriers = pd.concat([couriers, couriers.iloc[[0]].assign(date=sunday)], ignore_index=True)
        # Another weekend's orders have no staffing and must not pollute the prior.
        orders = pd.concat([orders, orders.iloc[[0]].assign(date=pd.Timestamp("2026-11-07"), orders=100)], ignore_index=True)
        table = rp.build_productivity_table(orders, couriers, segments, pd.date_range("2026-11-02", periods=7))
        weekend = table[table.day_type.eq("weekend")].iloc[0]
        self.assertEqual(weekend.orders, 20)
        self.assertEqual(weekend.source_orders, 120)
        self.assertEqual(weekend.overall_orders, 32)
        self.assertEqual(weekend.overall_courier_hours, 8)
        self.assertEqual(weekend.observed_dates, 1)
        self.assertEqual(weekend.productivity_source, "location_all_days")
        self.assertAlmostEqual(weekend.productivity, 4)

    def test_few_dates_keep_previous_stage_even_with_many_courier_hours(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        table = rp.build_productivity_table(orders.iloc[:1], couriers.iloc[:1].assign(couriers=10), segments, dates)
        self.assertTrue(table.productivity.isna().all())
        self.assertEqual(table.productivity_source.tolist(), ["model_fallback"])
        hourly = orders.iloc[:1].rename(columns={"orders": "predicted_orders"}).assign(slots_needed=3)
        hourly["time_segment"] = "lunch"
        result, _ = rp.apply_recent_productivity(hourly, table)
        self.assertEqual(result.slots_needed.tolist(), [3])

    def test_empty_orders_still_count_recorded_idle_time(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        table = rp.build_productivity_table(orders.iloc[:0], couriers, segments, dates)
        self.assertEqual(table.orders.sum(), 0)
        self.assertEqual(table.courier_hours.sum(), 6)
        self.assertEqual(table.productivity.tolist(), [rp.PRODUCTIVITY_MIN])

    def test_orders_without_any_staffing_cannot_establish_productivity(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        table = rp.build_productivity_table(orders, couriers.iloc[:0], segments, dates)
        self.assertTrue(table.productivity.isna().all())
        self.assertEqual(table.orders_without_staffing.sum(), 12)
        self.assertEqual(table.orders.sum(), 0)

    def test_empty_inputs_have_stable_schema(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        table = rp.build_productivity_table(orders.iloc[:0], couriers.iloc[:0], segments, dates)
        self.assertTrue(table.empty)
        self.assertEqual(table.columns.tolist(), rp.PRODUCTIVITY_COLUMNS)

    def test_date_normalization_history_bounds_and_duplicate_counts(self):
        orders, couriers, segments, dates = self.productivity_fixture()
        orders = pd.concat([orders, orders.iloc[[0]]], ignore_index=True)
        couriers = pd.concat([couriers, couriers.iloc[[0]]], ignore_index=True)
        orders["date"] = pd.to_datetime(orders.date).dt.tz_localize("Europe/Moscow")
        couriers["date"] = pd.to_datetime(couriers.date).dt.strftime("%Y-%m-%d")
        orders = pd.concat([orders, orders.iloc[[0]].assign(date=pd.Timestamp("2026-11-01", tz="Europe/Moscow"), orders=100)], ignore_index=True)
        table = rp.build_productivity_table(orders, couriers, segments, dates)
        self.assertEqual(table.orders.sum(), 16)
        self.assertEqual(table.courier_hours.sum(), 8)
        self.assertEqual(table.observed_dates.tolist(), [3])
        self.assertAlmostEqual(table.productivity.iloc[0], 2)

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
