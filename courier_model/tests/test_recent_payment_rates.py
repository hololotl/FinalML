import unittest

import numpy as np
import pandas as pd

from courier_model import business_reports as br
from courier_model.orders_payment_report import aggregate_payment_rates, build_payment_rows, load_payment_rows
from courier_model.partner_grouping import load_partner_grouping


class RecentPaymentRateTests(unittest.TestCase):
    def setUp(self):
        self.start = pd.Timestamp("2026-10-19", tz="Europe/Moscow")
        self.finish = pd.Timestamp("2026-11-16", tz="Europe/Moscow")
        delivered = pd.Timestamp("2026-11-09 09:15", tz="Europe/Moscow")
        dates = [
            delivered, delivered, delivered, delivered, delivered,
            delivered, self.start - pd.Timedelta(milliseconds=1), self.finish,
        ]
        self.orders = pd.DataFrame({
            "location_id": ["1", "1", "482", "1", "1", "1", "1", "1"],
            "delivering_at": [date.value // 1_000_000 for date in dates],
            "c_rate_total": [10_000, 20_000, 50_000, 0, None, -100, 900_000, 900_000],
        })

    def test_rates_use_positive_pay_in_kopecks_and_exact_history_window(self):
        rows = build_payment_rows(self.orders, self.start, self.finish)
        own = rows[rows.location_id.eq("1")].iloc[0]
        self.assertEqual(own.hour_from, 9)
        self.assertEqual(own.orders_count, 2)
        self.assertAlmostEqual(own.sum_c_rate_total_rub, 300.0)
        self.assertAlmostEqual(own.avg_c_rate_total_rub, 150.0)
        self.assertEqual(rows.orders_count.sum(), 3)

    def test_partner_payment_is_weighted_by_orders_after_grouping(self):
        rows = build_payment_rows(self.orders, self.start, self.finish)
        own = rows[rows.location_id.eq("1")].copy()
        own["location_id"] = "69"
        combined = pd.concat([own, rows[rows.location_id.eq("482")]], ignore_index=True)
        rates = aggregate_payment_rates(combined, load_partner_grouping())
        self.assertEqual(rates.planning_location_id.tolist(), ["69"])
        self.assertEqual(rates.orders_count.iloc[0], 3)
        self.assertAlmostEqual(rates.avg_c_rate_total_rub.iloc[0], 800.0 / 3)

    def test_shared_order_loader_supplies_payment_data(self):
        calls = []

        def loader(engine, start_ms, finish_ms):
            calls.append((start_ms, finish_ms))
            return self.orders

        rows = load_payment_rows(
            object(), self.start, self.finish, order_history_loader=loader,
            location_names={"1": "Test restaurant"},
        )
        self.assertEqual(calls, [(self.start.value // 1_000_000, self.finish.value // 1_000_000)])
        self.assertEqual(rows.loc[rows.location_id.eq("1"), "location_name"].iloc[0], "Test restaurant")

    def test_empty_history_and_missing_rates_are_explicit(self):
        rows = build_payment_rows(self.orders.iloc[:0], self.start, self.finish)
        self.assertTrue(rows.empty)
        rates = aggregate_payment_rates(rows, load_partner_grouping())
        values, sources = br._hourly_payment_rates("1", [12], br.build_payment_lookups(rates))
        self.assertTrue(np.isnan(values[0]))
        self.assertEqual(sources, ["missing"])
