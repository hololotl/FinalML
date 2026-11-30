import unittest

import numpy as np
import pandas as pd

from courier_model import business_reports as br
from courier_model import hourly_order_profile as hop
from courier_model import recent_productivity as rp


class HourlyOrderProfileTests(unittest.TestCase):
    def setUp(self):
        self.orders = pd.DataFrame([
            {"location_id": "1", "date": "2026-10-19", "hour": 12, "orders": 900},
            {"location_id": "1", "date": "2026-10-19", "hour": 13, "orders": 100},
            {"location_id": "1", "date": "2026-10-24", "hour": 12, "orders": 100},
            {"location_id": "1", "date": "2026-10-24", "hour": 13, "orders": 900},
        ])

    def test_weekday_and_weekend_use_different_recent_profiles(self):
        profiles = hop.build_hourly_order_profiles(self.orders)
        weekday, _ = profiles.weights("1", "2026-11-23", [12, 13])
        weekend, details = profiles.weights("1", "2026-11-28", [12, 13])
        self.assertGreater(weekday[0], 0.85)
        self.assertGreater(weekend[1], 0.85)
        self.assertAlmostEqual(weekend.sum(), 1.0)
        self.assertEqual(details["location_day_type_orders"], 1000)

    def test_thin_sample_blends_and_new_hour_gets_positive_weight(self):
        orders = self.orders.iloc[:1].assign(orders=1)
        profiles = hop.build_hourly_order_profiles(orders)
        weights, details = profiles.weights("1", "2026-11-23", [12, 13])
        self.assertGreater(weights[1], 0.3)
        self.assertLess(details["location_day_type_weight"], 0.1)
        self.assertAlmostEqual(weights.sum(), 1.0)

    def test_fallbacks_use_recent_location_then_network_then_uniform(self):
        profiles = hop.build_hourly_order_profiles(self.orders.iloc[:2])
        _, details = profiles.weights("1", "2026-11-28", [12, 13])
        self.assertEqual(details["profile_source"], "recent_location_all_days")
        _, details = profiles.weights("2", "2026-11-23", [12, 13])
        self.assertEqual(details["profile_source"], "recent_network_day_type")
        weights, details = profiles.weights("2", "2026-11-28", [12, 13])
        np.testing.assert_allclose(weights, [0.5, 0.5])
        self.assertEqual(details["profile_source"], "uniform")

    def test_expansion_preserves_vehicle_totals_inside_work_window(self):
        profiles = hop.build_hourly_order_profiles(self.orders)
        forecast = pd.DataFrame([{
            "location_id": "1", "segment_datetime": pd.Timestamp("2026-11-28 12:00", tz="Europe/Moscow"),
            "segment": "medium", "time_segment": "block_12_18",
            "auto_order_prediction": 12.0, "bike_order_prediction": 7.0,
            "auto_slots_needed": 2, "bike_slots_needed": 1,
        }])
        audit = []
        hourly = br.expand_to_hourly_demand(
            forecast, order_profiles=profiles,
            work_interval_lookup={("1", 5): [(13, 16)]}, profile_audit=audit,
        )
        self.assertEqual(set(hourly.hour), {13, 14, 15})
        totals = hourly.groupby("vehicle_type").predicted_orders.sum()
        self.assertAlmostEqual(totals["auto"], 12.0)
        self.assertAlmostEqual(totals["bike"], 7.0)
        self.assertAlmostEqual(sum(row["weight"] for row in audit), 1.0)
        self.assertTrue(all(row["day_type"] == "weekend" for row in audit))

    def test_closed_segment_is_audited_without_allocating_to_closed_hours(self):
        forecast = pd.DataFrame([{
            "location_id": "1", "segment_datetime": pd.Timestamp("2026-11-28 00:00", tz="Europe/Moscow"),
            "segment": "medium", "time_segment": "block_00_06",
            "auto_order_prediction": 3.0, "bike_order_prediction": 1.0,
            "auto_slots_needed": 1, "bike_slots_needed": 1,
        }])
        audit = []
        hourly = br.expand_to_hourly_demand(
            forecast, work_interval_lookup={("1", 5): [(9, 23)]}, profile_audit=audit,
        )
        self.assertTrue(hourly.empty)
        self.assertEqual(audit[0]["unallocated_orders"], 4.0)

    def test_profile_load_uses_cutoff_and_groups_partner_orders(self):
        cutoff = pd.Timestamp("2026-11-16", tz="Europe/Moscow")
        calls = []

        def loader(engine, start, finish):
            calls.append((start, finish))
            return pd.DataFrame({
                "location_id": [482], "vehicle": [1],
                "delivering_at": [(cutoff - pd.Timedelta(days=1)).value // 1_000_000],
            })

        hourly = rp.load_recent_orders_by_hour(
            cutoff, {"482": "69"}, source_engine=object(),
            order_history_loader=loader, lookback_days=hop.HISTORY_DAYS,
        )
        self.assertEqual(calls, [(
            (cutoff - pd.Timedelta(days=28)).value // 1_000_000,
            cutoff.value // 1_000_000,
        )])
        self.assertEqual(hourly.location_id.tolist(), ["69"])
        self.assertEqual(hourly.orders.sum(), 1)
