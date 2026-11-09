import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

import main as pipeline
from courier_model import main as cm
from courier_model import business_reports as br


class PipelineTests(unittest.TestCase):
    def test_pipeline_passes_frames_and_auxiliary_results_without_csv_reads(self):
        orders = pd.DataFrame({"prediction": [10.0]})
        forecast = pd.DataFrame({"orders_prediction": [10.0]})
        actual = pd.DataFrame({"shift_overlap_hours": [3.0]})
        audit = pd.DataFrame({"orders_moved": [2.0]})
        courier_result = cm.CourierRunResult(forecast, actual, audit, Path("unused"))
        reports = {"business_shift_plan": pd.DataFrame({"slots_to_create": [1]})}
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pipeline.orders_model, "run_forecast", return_value=orders) as first, \
             patch.object(cm, "run_courier_forecast", return_value=courier_result) as second, \
             patch.object(br, "run_business_reports", return_value=reports) as third, \
             patch("pandas.read_csv", side_effect=AssertionError("Intermediate CSV read")), \
             contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.run_pipeline("2026-11-09", "2026-11-16", output_dir=directory)
        self.assertIs(second.call_args.args[0], orders)
        self.assertIs(third.call_args.args[0], forecast)
        self.assertIs(third.call_args.kwargs["actual_slots"], actual)
        self.assertIs(third.call_args.kwargs["partner_order_audit"], audit)
        self.assertIs(first.call_args.kwargs["source_engine"], second.call_args.kwargs["source_engine"])
        self.assertIs(first.call_args.kwargs["source_engine"], third.call_args.kwargs["source_engine"])
        self.assertFalse(third.call_args.kwargs["use_actual_holdout"])
        self.assertEqual(first.call_args.args[0], pd.Timestamp("2026-11-09", tz="Europe/Moscow"))
        self.assertIs(result.orders, orders)
        self.assertIs(result.couriers, courier_result)
        self.assertIs(result.reports, reports)

    def test_empty_orders_skip_downstream_stages(self):
        with patch.object(pipeline.orders_model, "run_forecast", return_value=pd.DataFrame()), \
             patch.object(cm, "run_courier_forecast") as second, \
             patch.object(br, "run_business_reports") as third, \
             contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.run_pipeline("2026-11-09", "2026-11-16")
        second.assert_not_called()
        third.assert_not_called()
        self.assertIsNone(result.couriers)

    def test_invalid_period_fails_before_running_any_stage(self):
        with patch.object(pipeline.orders_model, "run_forecast") as first:
            with self.assertRaises(ValueError):
                pipeline.run_pipeline("2026-11-16", "2026-11-09")
        first.assert_not_called()

    def test_default_is_next_monday_and_seven_days(self):
        with patch.dict("os.environ", {"FORECAST_START": "", "FORECAST_FINISH": ""}), \
             patch.object(pipeline.orders_model, "run_forecast", return_value=pd.DataFrame()) as first, \
             contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.run_pipeline()
        start, finish = first.call_args.args
        self.assertEqual(start.dayofweek, 0)
        self.assertEqual(start.hour, 0)
        self.assertEqual(finish - start, pd.Timedelta(days=7))
        self.assertGreater(start, pd.Timestamp.now(tz="Europe/Moscow"))
        self.assertIn("pipeline_runs", result.output_dir.parts)

    def test_prediction_preparation_matches_csv_and_preserves_input(self):
        frame = pd.DataFrame({"location_id": [69], "segment_datetime": ["2026-11-09 12:00:00+03:00"],
                              "time_segment": ["block_12_18"], "prediction": [15.0]})
        before = frame.copy(deep=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "orders.csv"
            frame.to_csv(path, index=False)
            pd.testing.assert_frame_equal(cm.prepare_predictions(frame), cm.load_predictions(path))
        pd.testing.assert_frame_equal(frame, before)

    def test_actual_hours_use_supplied_frame_even_when_file_is_missing(self):
        frame = pd.DataFrame({"vehicle_type": ["auto", "bike"], "shift_overlap_hours": [10.0, 4.5]})
        before = frame.copy(deep=True)
        with patch("pandas.read_csv", side_effect=AssertionError("Unexpected CSV read")):
            self.assertEqual(br.load_actual_courier_hours("/missing/forecast.csv", frame), {"auto": 10.0, "bike": 4.5})
            self.assertEqual(br.load_actual_courier_hours("/missing/forecast.csv", frame.iloc[:0]), {"auto": 0.0, "bike": 0.0})
        pd.testing.assert_frame_equal(frame, before)

    def test_shift_options_do_not_mutate_global_configuration(self):
        import numpy as np
        demand = np.zeros(24, dtype=int)
        demand[10:12] = 1
        kwargs = dict(location_id="1", date="2026-11-09", segment="medium", vehicle_type="auto",
                      demand=demand, hourly_orders=demand.astype(float), hourly_earnings=demand * 100.0,
                      open_intervals=[(8, 18)])
        original = br.MINIMIZE_SHIFT_OVERCOVERAGE
        trimmed = br.build_single_courier_open_shifts(**kwargs, minimize_overcoverage=True)
        full = br.build_single_courier_open_shifts(**kwargs, minimize_overcoverage=False)
        self.assertEqual((trimmed[0]["shift_start"], trimmed[0]["shift_finish"]), ("10:00", "12:00"))
        self.assertEqual((full[0]["shift_start"], full[0]["shift_finish"]), ("08:00", "18:00"))
        self.assertEqual(br.MINIMIZE_SHIFT_OVERCOVERAGE, original)


if __name__ == "__main__":
    unittest.main()
