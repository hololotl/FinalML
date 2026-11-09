import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, event, select, func

import main as pipeline
from pipeline_service.settings import Settings
from pipeline_service.storage import ResultStore, frames, rows, stages


class SettingsTests(unittest.TestCase):
    def test_settings_are_read_at_call_time_and_paths_do_not_depend_on_cwd(self):
        settings = Settings.from_env({"DB_URL": "postgresql://user:secret@localhost:1338/coffee"})
        self.assertTrue(settings.model_artifact_path.is_absolute())
        self.assertEqual(settings.source_db_url, "postgresql://user:secret@localhost:1338/coffee")
        self.assertNotIn("secret", repr(settings))
        self.assertNotIn("source_db_url", settings.snapshot())

    def test_results_cannot_target_source_database_even_under_another_user(self):
        with self.assertRaisesRegex(ValueError, "separate"):
            Settings.from_env({"SOURCE_DB_URL": "postgresql://reader:a@localhost:1338/coffee",
                               "RESULTS_DB_URL": "postgresql://writer:b@127.0.0.1:1338/coffee"})

    def test_invalid_limits_and_credentials_redaction(self):
        with self.assertRaises(ValueError):
            Settings.from_env({"RESULTS_BATCH_SIZE": "0"})
        settings = Settings.from_env({"SOURCE_DB_URL": "postgresql://user:private-password@localhost/coffee"})
        error = settings.safe_error(RuntimeError("Cannot open " + settings.source_db_url + " private-password"))
        self.assertNotIn("private-password", str(error))


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite://")
        @event.listens_for(self.engine, "connect")
        def foreign_keys(connection, record):
            connection.execute("PRAGMA foreign_keys=ON")
        self.store = ResultStore(self.engine, batch_size=2)
        self.store.initialize()
        self.store.initialize()  # Explicit initialization is idempotent.
        self.store.create_run("run-1", {"period": "2026-11-09"})

    def tearDown(self):
        self.engine.dispose()

    def test_bulk_snapshot_retains_order_columns_and_empty_frame(self):
        frame = pd.DataFrame({"location_id": ["69", "4", "8"], "prediction": [1.5, np.nan, np.inf],
                              "segment_datetime": pd.to_datetime(["2026-11-09T00:00:00+03:00"] * 3)})
        self.store.start_stage("run-1", "orders")
        statements = []
        @event.listens_for(self.engine, "before_cursor_execute")
        def record(connection, cursor, statement, parameters, context, many):
            if statement.startswith("INSERT INTO pipeline_frame_rows"):
                statements.append((statement, many))
        self.store.finish_stage("run-1", "orders", {"orders_forecast": frame, "empty_audit": pd.DataFrame(columns=["reason"])}, 1.0)
        result = self.store.get_frame("run-1", "orders_forecast")
        self.assertEqual(result.location_id.tolist(), ["69", "4", "8"])
        self.assertEqual(result.prediction.iloc[0], 1.5)
        self.assertTrue(result.prediction.iloc[1:].isna().all())
        self.assertEqual(self.store.get_frame("run-1", "empty_audit").columns.tolist(), ["reason"])
        self.assertEqual(len(statements), 2)  # batches of 2 and 1, not one INSERT per row
        with self.engine.connect() as connection:
            self.assertEqual(set(connection.execute(select(rows.c.business_date)).scalars()), {"2026-11-09"})

    def test_failed_snapshot_rolls_back_rows_metadata_and_completion(self):
        self.store.start_stage("run-1", "orders")
        valid = pd.DataFrame({"prediction": [1.0]})
        invalid = pd.DataFrame([[1, 2]], columns=["duplicate", "duplicate"])
        with self.assertRaises(ValueError):
            self.store.finish_stage("run-1", "orders", {"first": valid, "invalid": invalid}, 1.0)
        with self.engine.connect() as connection:
            self.assertEqual(connection.scalar(select(func.count()).select_from(frames)), 0)
            self.assertEqual(connection.scalar(select(func.count()).select_from(rows)), 0)
            self.assertEqual(connection.scalar(select(stages.c.status)), "running")

    def test_cannot_publish_partial_run_or_modify_a_finished_stage(self):
        self.store.start_stage("run-1", "orders")
        self.store.finish_stage("run-1", "orders", {}, 0)
        with self.assertRaises(RuntimeError):
            self.store.finish_stage("run-1", "orders", {}, 0)
        with self.assertRaises(RuntimeError):
            self.store.complete_run("run-1", 0, {})
        for name in ("couriers", "shifts"):
            self.store.start_stage("run-1", name)
            self.store.finish_stage("run-1", name, {}, 0, skipped=True)
        self.store.complete_run("run-1", 1, {"locations": 0})
        self.store.fail_run("run-1", 2, {"type": "late error"})
        self.assertEqual(self.store.get_run("run-1")["status"], "completed")

    def test_same_report_name_in_different_stages_is_not_overwritten(self):
        for stage, value in [("orders", 1), ("couriers", 2)]:
            self.store.start_stage("run-1", stage)
            self.store.finish_stage("run-1", stage, {"audit": pd.DataFrame({"value": [value]})}, 0)
        self.assertEqual(self.store.get_frame("run-1", "audit", stage="orders").value.iloc[0], 1)
        self.assertEqual(self.store.get_frame("run-1", "couriers/audit").value.iloc[0], 2)

    def test_pipeline_failure_keeps_completed_stage_and_marks_run_failed(self):
        orders = pd.DataFrame({"prediction": [10.0]})
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pipeline.orders_model, "run_forecast", return_value=orders), \
             patch.object(pipeline.courier_model, "run_courier_forecast", side_effect=RuntimeError("courier failed")), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "courier failed"):
                pipeline.run_pipeline("2026-11-09", "2026-11-16", output_dir=directory, result_store=self.store)
        with self.engine.connect() as connection:
            run_id = connection.execute(select(stages.c.run_id).where(stages.c.run_id != "run-1")).scalar()
            status = dict(connection.execute(select(stages.c.stage, stages.c.status).where(stages.c.run_id == run_id)).all())
        self.assertEqual(status, {"orders": "completed", "couriers": "failed"})
        self.assertEqual(self.store.get_run(run_id)["status"], "failed")
        self.assertEqual(len(self.store.get_frame(run_id, "orders_forecast")), 1)

    def test_empty_pipeline_persists_skipped_stages_and_completes(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(pipeline.orders_model, "run_forecast", return_value=pd.DataFrame(columns=["prediction"])), \
             contextlib.redirect_stdout(io.StringIO()):
            result = pipeline.run_pipeline("2026-11-09", "2026-11-16", output_dir=directory, result_store=self.store)
        self.assertEqual(self.store.get_run(result.run_id)["status"], "completed")
        with self.engine.connect() as connection:
            status = dict(connection.execute(select(stages.c.stage, stages.c.status).where(stages.c.run_id == result.run_id)).all())
        self.assertEqual(status, {"orders": "completed", "couriers": "skipped", "shifts": "skipped"})
