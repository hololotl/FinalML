import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import create_engine

from week_model import main as wm
from week_model import forecast
from courier_model.partner_grouping import apply_partner_grouping, load_partner_grouping


class SeasonalMeanTest(unittest.TestCase):
    def make_grid(self, segment):
        dates = pd.date_range("2026-08-01", "2026-09-14", tz="Europe/Moscow")
        rows = [
            {"location_id": loc, "date": date, "time_segment": time,
             "orders_count": 1.0, "open_hours": 1.0}
            for loc in ("1", "2") for date in dates
            for time in wm.get_segment_order_for_rest_segment(segment)
        ]
        return pd.DataFrame(rows)

    def test_average_is_calendar_aligned_and_isolates_locations_and_segments(self):
        for segment in ("low", "mega"):
            with self.subTest(segment=segment):
                frame = self.make_grid(segment)
                target_date = frame.date.max()
                time = frame.time_segment.iloc[0]
                own_segment = (frame.location_id == "1") & (frame.time_segment == time)
                for days, value in zip((14, 21, 28, 35), (20, 12, 14, 14)):
                    frame.loc[own_segment & (frame.date == target_date - pd.Timedelta(days=days)), "orders_count"] = value
                # Neither a recent spike nor the target's own orders may leak in.
                frame.loc[own_segment & (frame.date >= target_date - pd.Timedelta(days=13)), "orders_count"] = 999
                target = own_segment & (frame.date == target_date)
                values = wm.seasonal_mean_2_5_weeks(frame.sample(frac=1, random_state=42))
                self.assertAlmostEqual(values.loc[frame.index[target][0]], 15.0)

    def test_missing_date_does_not_shift_weekday_and_zero_counts_as_observed(self):
        frame = pd.DataFrame({
            "location_id": ["1"] * 5,
            "date": pd.to_datetime(["2026-08-10", "2026-08-24", "2026-08-30", "2026-08-31", "2026-09-14"]),
            "time_segment": ["lunch"] * 5,
            "orders_count": [0.0, 12.0, 900.0, 20.0, np.nan],
            "open_hours": [4.0] * 5,
        })
        self.assertAlmostEqual(wm.seasonal_mean_2_5_weeks(frame).iloc[-1], 32 / 3)
        self.assertEqual(wm.seasonal_mean_2_5_weeks(frame).iloc[0], 0)

    def test_closed_and_unknown_history_are_ignored(self):
        frame = pd.DataFrame({
            "location_id": ["1"] * 4,
            "date": pd.to_datetime(["2026-08-17", "2026-08-24", "2026-08-31", "2026-09-14"]),
            "time_segment": ["lunch"] * 4,
            "orders_count": [999.0, np.nan, 20.0, np.nan],
            "open_hours": [0.0, 4.0, 4.0, 4.0],
        })
        self.assertEqual(wm.seasonal_mean_2_5_weeks(frame).iloc[-1], 20)

    def test_feature_is_available_to_all_current_experiments(self):
        features, categories = wm.build_feature_matrix(pd.DataFrame(columns=wm.CAT_FEATURES))
        for config in wm.build_experiment_configs():
            self.assertIn("seasonal_mean_2_5_weeks", wm.apply_feature_ablation(features, config["feature_ablation"]))


class ActivityFilterTest(unittest.TestCase):
    def test_forecast_uses_archived_category_and_classifies_unlisted_locations(self):
        start = pd.Timestamp("2026-11-23", tz="Europe/Moscow")
        history = pd.DataFrame({
            "location_id": ["12", "606", "606"],
            "delivering_at": [
                int((start - pd.Timedelta(days=d) + pd.Timedelta(hours=12)).timestamp() * 1000)
                for d in (15, 16, 17)
            ],
        })
        with patch.object(wm, "load_work_hours_df", return_value=None):
            features = forecast.build_feature_frame_until_forecast(
                start, start + pd.Timedelta(days=7), source_engine=object(),
                order_history_loader=lambda *_: history,
            )

        target = features[features.segment_datetime.ge(start)]
        labels = target.groupby("location_id").segment.first().to_dict()
        self.assertEqual(labels, {"12": "high", "606": "mega"})
        self.assertIn("lunch", target.loc[target.location_id.eq("12"), "time_segment"].values)

    def test_forecast_loads_only_orders_in_the_sixty_day_window(self):
        start = pd.Timestamp("2026-11-16", tz="Europe/Moscow")
        cutoff = start - pd.Timedelta(days=7)
        oldest = cutoff - pd.Timedelta(days=60)
        engine = create_engine("sqlite://")
        orders = pd.DataFrame({
            wm.LOCATION_COLUMN: ["old", "included", "recent", "at_cutoff", "gap", "future"],
            wm.TIMESTAMP_COLUMN: [
                ts.value // 1_000_000 for ts in (
                    oldest - pd.Timedelta(milliseconds=1), oldest,
                    cutoff - pd.Timedelta(milliseconds=1), cutoff,
                    start - pd.Timedelta(days=1),
                    start + pd.Timedelta(days=1),
                )
            ],
        })
        try:
            orders.to_sql(wm.TABLE_NAME, engine, index=False)
            with patch.object(wm, "prepare_data", wraps=wm.prepare_data) as prepare:
                features = forecast.build_feature_frame_until_forecast(
                    start, start + pd.Timedelta(days=7), source_engine=engine,
                    history_days=60, history_cutoff=cutoff,
                )
            loaded = prepare.call_args.args[0]
            self.assertEqual(loaded[wm.LOCATION_COLUMN].tolist(), ["recent", "included"])
            unknown = features[features.segment_datetime >= cutoff]
            self.assertFalse(unknown.empty)
            self.assertTrue(unknown.orders_count.isna().all())
            self.assertTrue((features.segment_datetime >= start).any())
        finally:
            engine.dispose()

    def test_exact_30_day_boundaries_and_future_orders(self):
        start = pd.Timestamp("2026-11-09", tz="Europe/Moscow")
        orders = pd.DataFrame({
            "location_id": ["boundary", "old", "recent", "at_start", "future"],
            wm.TIMESTAMP_COLUMN: [start - pd.Timedelta(days=30),
                                 start - pd.Timedelta(days=30, milliseconds=1),
                                 start - pd.Timedelta(milliseconds=1), start,
                                 start + pd.Timedelta(days=1)],
        })
        self.assertEqual(wm.active_planning_locations(orders, start), {"boundary", "recent"})

    def test_partner_activity_keeps_donor_active(self):
        start = pd.Timestamp("2026-11-09", tz="Europe/Moscow")
        orders = pd.DataFrame({"location_id": ["482"], wm.TIMESTAMP_COLUMN: [start - pd.Timedelta(days=1)]})
        grouped = apply_partner_grouping(orders, load_partner_grouping())
        self.assertEqual(wm.active_planning_locations(grouped, start), {"69"})

    def test_forecast_pipeline_skips_inactive_and_future_only_locations(self):
        start = pd.Timestamp("2026-09-14", tz="Europe/Moscow")
        orders = pd.DataFrame({
            "location_id": ["482", "482", "3", "3", "1", "2"],
            wm.TIMESTAMP_COLUMN: [int(date.timestamp() * 1000) for date in [
                start - pd.Timedelta(days=40), start - pd.Timedelta(days=1),
                start - pd.Timedelta(days=40), start - pd.Timedelta(days=2),
                start - pd.Timedelta(days=40), start + pd.Timedelta(days=1),
            ]],
        })
        with patch.object(wm, "build_engine"), \
             patch.object(wm, "load_orders", return_value=orders), \
             patch.object(wm, "load_work_hours_df", return_value=None):
            features = forecast.build_feature_frame_until_forecast(start, start + pd.Timedelta(days=7))
        target = features[features.segment_datetime >= start]
        self.assertEqual(set(target.location_id), {"69", "3"})
        self.assertIn("seasonal_mean_2_5_weeks", target.columns)
        self.assertTrue(target.orders_count.isna().all())

    def test_no_active_locations_writes_empty_forecast_without_predicting(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        frame = pd.DataFrame({"segment_datetime": pd.DatetimeIndex([], tz="Europe/Moscow")})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "forecast.csv"
            with patch.object(forecast, "OUTPUT_PATH", path), \
                 patch.object(forecast, "load_model_artifact", return_value={}), \
                 patch.object(forecast, "build_feature_frame_until_forecast", return_value=frame), \
                 patch.object(wm, "_predict_with_model_bundles") as predict:
                forecast.main()
            predict.assert_not_called()
            self.assertEqual(pd.read_csv(path).columns.tolist(), [
                "location_id", "segment_datetime", "segment", "time_segment",
                "orders_count", "prediction", "error", "abs_error",
            ])
            self.assertTrue(pd.read_csv(path).empty)


if __name__ == "__main__":
    unittest.main()
