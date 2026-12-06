import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from courier_model import recent_productivity as rp
from experiments.staffing_formula_calibration import (
    DEFAULT, FORMULAS, Formula, LocalExperiment, comparison_metrics,
    formula_slots, plan_hour_counts, productivity_inputs,
    select_parameters, selected_slots, validate_split, json_safe,
)


class StaffingFormulaCalibrationTests(unittest.TestCase):
    def test_default_reproduces_production_rounding_and_missing_data_fallback(self):
        hourly = pd.DataFrame({
            "location_id": ["1"] * 7 + ["2"], "date": ["2026-11-16"] * 8,
            "hour": list(range(8)), "vehicle_type": ["bike"] * 8,
            "time_segment": ["lunch"] * 8, "slots_needed": [3] * 8,
            "predicted_orders": [0, 1.38, 1.4, 1.42, 3.2, 5.4, 10, 100],
        })
        table = pd.DataFrame([{"location_id": "1", "vehicle_type": "bike",
            "time_segment": "lunch", "day_type": "weekday", "productivity": 2.0}])
        with patch.object(rp, "SLOT_CEIL_TOLERANCE", 0.7):
            expected, _ = rp.apply_recent_productivity(hourly, table)
        frame = productivity_inputs(hourly, table)
        np.testing.assert_array_equal(formula_slots(frame, DEFAULT, constrained=False), expected.slots_needed)

    def frame(self, need=1.6, actual=2, dates=14):
        return pd.DataFrame({"location_id": ["1"] * dates, "vehicle_type": ["auto"] * dates,
            "raw_need": [need] * dates, "fallback_slots": [0] * dates,
            "effective_lo": [0] * dates, "effective_hi": [10] * dates, "staffing_minimum": [0] * dates,
            "actual_couriers": [actual] * dates, "date": pd.date_range("2026-09-21", periods=dates).strftime("%Y-%m-%d"),
            "week_start": ["2026-09-21"] * dates})

    def test_twenty_candidates_include_default_and_respect_constraints(self):
        self.assertEqual(len(FORMULAS), 20)
        self.assertEqual(len(set(FORMULAS)), 20)
        self.assertIn(DEFAULT, FORMULAS)
        frame = self.frame()
        frame["effective_hi"], frame["staffing_minimum"] = 1, 2
        np.testing.assert_array_equal(formula_slots(frame, Formula(1.6, 0)), np.full(len(frame), 2))

    def test_selection_improves_fit_but_ties_prefer_default(self):
        params, candidates = select_parameters(self.frame(), min_actual_hours=1)
        self.assertEqual(len(candidates), 20)
        self.assertEqual(params[0]["fit_selected_error_hours"], 0)
        self.assertGreater(params[0]["fit_default_error_hours"], 0)
        frame = self.frame(need=0, actual=0)
        params, _ = select_parameters(frame, min_actual_hours=0, min_active_dates=0)
        self.assertEqual(params[0]["formula_id"], DEFAULT.key)

    def test_thin_groups_and_unseen_locations_keep_default(self):
        frame = self.frame(dates=1)
        params, _ = select_parameters(frame)
        self.assertEqual(params[0]["selection_reason"], "insufficient_history_default")
        self.assertEqual(params[0]["formula_id"], DEFAULT.key)
        np.testing.assert_array_equal(selected_slots(frame, []), formula_slots(frame, DEFAULT, constrained=False))

    def test_temporal_split_enforces_seven_day_forecast_gap(self):
        validate_split("2026-09-21", "2026-11-02", "2026-11-09", "2026-11-23")
        with self.assertRaises(ValueError):
            validate_split("2026-09-21", "2026-11-09", "2026-11-09", "2026-11-23")
        with self.assertRaises(ValueError):
            validate_split("2026-09-22", "2026-11-02", "2026-11-09", "2026-11-23")

    def test_history_loader_rejects_target_week_orders(self):
        exp = object.__new__(LocalExperiment)
        cutoff = pd.Timestamp("2026-11-09", tz="Europe/Moscow")
        loader = exp.history_loader(cutoff)
        with self.assertRaises(ValueError):
            loader(None, int(cutoff.value // 1_000_000), int((cutoff + pd.Timedelta(days=1)).value // 1_000_000))

    def test_report_json_has_null_instead_of_invalid_nan_tokens(self):
        self.assertEqual(json_safe({"gate": [float("nan"), float("inf"), np.int64(2)]}), {"gate": [None, None, 2]})

    def test_oracle_uses_total_orders_with_historical_transport_shares(self):
        exp = object.__new__(LocalExperiment)
        exp.totals = pd.DataFrame([{"location_id": "1", "date": "2026-11-16", "hour": 12, "orders": 10}])
        hourly = pd.DataFrame({"location_id": ["1", "1"], "date": ["2026-11-16"] * 2,
            "hour": [12, 12], "time_segment": ["lunch"] * 2, "vehicle_type": ["auto", "bike"],
            "predicted_orders": [0, 0], "avg_payment_per_order_rub": [100, 100]})
        forecast = pd.DataFrame([{"location_id": "1", "segment_datetime": pd.Timestamp("2026-11-16", tz="Europe/Moscow"),
            "time_segment": "lunch", "auto_order_share": 0.6, "bike_order_share": 0.4}])
        actual = exp.apply_oracle_hours(hourly, forecast)
        self.assertEqual(actual.predicted_orders.tolist(), [6, 4])
        self.assertEqual(actual.predicted_earning_pool_rub.tolist(), [600, 400])

    def test_shift_counts_use_same_half_hour_threshold_as_schedule_target(self):
        plan = pd.DataFrame([{"location_id": "1", "date": "2026-11-16", "vehicle_type": "auto",
            "shift_start": 7.5, "shift_finish": 9.5, "slots_to_create": 2}])
        counts = plan_hour_counts(plan)
        self.assertEqual(counts.hour.tolist(), [7, 8, 9])
        self.assertEqual(counts.planned.tolist(), [2, 2, 2])
        plan["shift_start"], plan["shift_finish"] = "07:30", "09:30"
        pd.testing.assert_frame_equal(plan_hour_counts(plan), counts)

    def test_error_counts_deficit_and_surplus_without_zero_night_inflation(self):
        frame = pd.DataFrame({"actual_couriers": [2, 1, 0], "planned": [1, 2, 0], "active_comparison": [True, True, False]})
        result = comparison_metrics(frame, "planned")
        self.assertEqual(result["understaffed_hours"], 1)
        self.assertEqual(result["overstaffed_hours"], 1)
        self.assertEqual(result["exact_active_share_pct"], 0)


if __name__ == "__main__":
    unittest.main()
