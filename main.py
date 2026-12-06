"""Run order forecasting, courier demand and shift planning in one process."""

import argparse
from dataclasses import dataclass
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import time
from uuid import uuid4

import pandas as pd

from week_model import forecast as orders_model
from courier_model import main as courier_model
from courier_model import business_reports
from courier_model import recent_productivity
from courier_model import hourly_order_profile
from courier_model import delivery_duration_report
from pipeline_service.settings import Settings
from pipeline_service.storage import ResultStore


PROJECT_DIR = Path(__file__).resolve().parent


@dataclass
class PipelineResult:
    orders: pd.DataFrame
    couriers: courier_model.CourierRunResult | None
    reports: dict[str, pd.DataFrame]
    output_dir: Path
    run_id: str = ""


def run_pipeline(
    forecast_start=None, forecast_finish=None, *, output_dir=None,
    model_artifact_path=None, use_actual_holdout=False,
    settings=None, result_store=None,
):
    """Return all stage results in memory, while keeping their debug CSVs.

    Defaults to the next Monday through the following Monday (exclusive).
    Each run uses history ending one week before the forecast starts and writes
    to a separate directory by default. Holdout selection is opt-in.
    """
    settings = Settings.from_env() if settings is None else settings
    if model_artifact_path is not None:
        settings = replace(settings, model_artifact_path=Path(model_artifact_path).resolve())
    settings.validate()
    now = pd.Timestamp.now(tz="Europe/Moscow")
    if forecast_start is None:
        forecast_start = os.getenv("FORECAST_START") or (
            now.normalize() + pd.Timedelta(days=7 - now.dayofweek)
        )
    start = orders_model.parse_moscow_datetime(forecast_start)
    if forecast_finish is None:
        forecast_finish = os.getenv("FORECAST_FINISH") or start + pd.Timedelta(days=7)
    finish = orders_model.parse_moscow_datetime(forecast_finish)
    if finish <= start:
        raise ValueError("forecast_finish must be greater than forecast_start (finish exclusive)")
    history_cutoff = start - pd.Timedelta(days=7)

    if output_dir is None:
        output_dir = (
            settings.output_root
            / f"{start:%Y_%m_%d}_{finish:%Y_%m_%d}"
            / now.strftime("run_%Y%m%d_%H%M%S_%f")
        )
    output_dir = Path(output_dir).resolve()
    started = time.perf_counter()
    run_id = str(uuid4())
    print(f"Pipeline: {start} -> {finish} (finish exclusive)", flush=True)
    print(f"History cutoff: {history_cutoff} (exclusive)", flush=True)
    print(f"Run ID: {run_id}", flush=True)
    print(f"Debug outputs: {output_dir}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    parameters = settings.snapshot() | {
        "forecast_start": start.isoformat(), "forecast_finish": finish.isoformat(),
        "history_cutoff": history_cutoff.isoformat(),
        "timezone": "Europe/Moscow", "use_actual_holdout": use_actual_holdout,
        "output_dir": str(output_dir), "algorithm": algorithm_snapshot(),
    }
    source_engine = settings.engine()
    results_engine = None
    store = result_store
    created = False
    shared_order_history = None

    def load_order_history(engine, start_ms, finish_ms):
        nonlocal shared_order_history
        if shared_order_history is None:
            history_start = min(
                history_cutoff - pd.Timedelta(days=settings.forecast_history_days),
                history_cutoff - pd.Timedelta(days=courier_model.HISTORY_LOOKBACK_DAYS),
                history_cutoff.normalize() - pd.Timedelta(days=recent_productivity.PRODUCTIVITY_LOOKBACK_DAYS),
                history_cutoff.normalize() - pd.Timedelta(days=hourly_order_profile.HISTORY_DAYS),
                history_cutoff - pd.Timedelta(days=delivery_duration_report.RECENT_HISTORY_DAYS),
            )
            shared_order_history = courier_model.load_order_vehicle_history(
                engine,
                courier_model.datetime_to_ms(history_start.floor("ms")),
                history_cutoff.ceil("ms").value // 1_000_000,
            )
        timestamps = shared_order_history[courier_model.TIMESTAMP_COLUMN]
        return shared_order_history.loc[(timestamps >= start_ms) & (timestamps < finish_ms)]

    try:
        if store is None and settings.results_db_url:
            results_engine = settings.engine(results=True)
            store = ResultStore(results_engine, settings.results_batch_size)
        if store is not None:
            # Schema installation is explicit (--init-results-db), never implicit DDL.
            store.create_run(run_id, parameters)
            created = True
        else:
            print("RESULTS_DB_URL is unset: CSV-only run; database persistence disabled.", flush=True)

        def execute_stage(name, calculate, frame_map):
            if store is not None:
                store.start_stage(run_id, name)
            stage_start = time.perf_counter()
            value = calculate()
            if store is not None:
                store.finish_stage(run_id, name, frame_map(value), time.perf_counter() - stage_start)
            return value

        print("[1/3] Forecasting orders", flush=True)
        orders = execute_stage("orders", lambda: orders_model.run_forecast(
            start, finish, output_path=output_dir / "orders.csv", artifact_path=settings.model_artifact_path,
            source_engine=source_engine, partner_mapping_path=settings.partner_mapping_path,
            history_days=settings.forecast_history_days, history_cutoff=history_cutoff,
            order_history_loader=load_order_history,
        ), lambda frame: {"orders_forecast": frame})
        couriers, reports = None, {}
        if orders.empty:
            print("No active restaurants to forecast; courier and shift stages skipped.", flush=True)
            if store is not None:
                for name in ("couriers", "shifts"):
                    store.start_stage(run_id, name)
                    store.finish_stage(run_id, name, {}, 0.0, skipped=True)
        else:
            print("[2/3] Calculating courier demand", flush=True)
            couriers = execute_stage("couriers", lambda: courier_model.run_courier_forecast(
                orders, output_dir=output_dir / "courier",
                source_engine=source_engine, partner_mapping_path=settings.partner_mapping_path,
                history_cutoff=history_cutoff, order_history_loader=load_order_history,
            ), lambda value: value.debug_frames or {
                "courier_forecast": value.forecast, "actual_slots_by_window": value.actual_slots,
                "partner_grouping_order_audit": value.partner_order_audit,
            })
            print("[3/3] Building hourly demand and shifts", flush=True)
            reports = execute_stage("shifts", lambda: business_reports.run_business_reports(
                couriers.forecast, output_dir=output_dir / "business", partner_order_audit=couriers.partner_order_audit,
                actual_slots=couriers.actual_slots, use_actual_holdout=use_actual_holdout,
                source_engine=source_engine, partner_mapping_path=settings.partner_mapping_path,
                delivery_hourly_rates=couriers.debug_frames.get("delivery_duration_by_planning_hour"),
                history_cutoff=history_cutoff, order_history_loader=load_order_history,
            ), lambda value: value)
        summary = {"orders_rows": len(orders), "locations": int(orders.location_id.nunique()) if "location_id" in orders else 0,
                   "predicted_orders": float(orders.prediction.sum()) if "prediction" in orders else 0.0,
                   "courier_rows": len(couriers.forecast) if couriers is not None else 0,
                   "shift_rows": len(reports.get("business_shift_plan", []))}
        if store is not None:
            store.complete_run(run_id, time.perf_counter() - started, summary)
        (output_dir / "run.json").write_text(json.dumps({"run_id": run_id, "status": "completed", "parameters": parameters, "summary": summary}, ensure_ascii=False, indent=2))
        print(f"Pipeline finished in {time.perf_counter() - started:.1f}s", flush=True)
        if reports:
            print(f"Business shift plan: {output_dir / 'business' / 'business_shift_plan_simple.csv'}", flush=True)
        return PipelineResult(orders, couriers, reports, output_dir, run_id)
    except BaseException as error:
        if store is not None and created:
            try:
                store.fail_run(run_id, time.perf_counter() - started, settings.safe_error(error))
            except Exception:
                logging.getLogger(__name__).error("Could not persist failure for run %s", run_id)
        raise
    finally:
        source_engine.dispose()
        if results_engine is not None:
            results_engine.dispose()


def algorithm_snapshot():
    """Record the effective existing algorithm knobs, without DB credentials."""
    from courier_model import staffing_corridor, recent_productivity
    result = {}
    for module in (courier_model, business_reports, staffing_corridor, recent_productivity, hourly_order_profile, delivery_duration_report):
        result[module.__name__] = {
            name: value for name, value in vars(module).items()
            if name.isupper() and not name.endswith(("URL", "PATH", "DIR", "COLUMNS", "IDS"))
            and isinstance(value, (bool, int, float, str, dict, list, tuple))
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", help="Forecast start, Moscow time; default: next Monday")
    parser.add_argument("--finish", help="Exclusive forecast finish; default: start + 7 days")
    parser.add_argument("--output-dir", type=Path, help="Directory for all debug outputs")
    parser.add_argument("--model-artifact", type=Path, help="Optional order model artifact")
    parser.add_argument("--init-results-db", action="store_true", help="Install the results schema, then exit")
    args = parser.parse_args()
    if args.init_results_db:
        settings = Settings.from_env()
        engine = settings.engine(results=True)
        try:
            ResultStore(engine, settings.results_batch_size).initialize()
        finally:
            engine.dispose()
        print("Results database schema is ready.")
        return
    return run_pipeline(
        args.start, args.finish, output_dir=args.output_dir,
        model_artifact_path=args.model_artifact,
    )


if __name__ == "__main__":
    main()
