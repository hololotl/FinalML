"""Offline, local-only experiment. Does not install parameters in /generate.

Example (finish dates are exclusive)::

    .venv/bin/python -m experiments.staffing_formula_calibration \
      --output pipeline_runs/staffing_formula_calibration_20261130

Fits 20 scale/tolerance pairs per planning location and vehicle on actual order
workloads. All production statistics end at target week start minus seven days.
Freezes parameters before two later test weeks. Evaluates both actual-hour order
inputs (oracle experiment) and the current saved order model, with the normal
corridor, minimum staffing, shift builder and production candidate gate intact.
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import make_url

from courier_model import business_reports as br
from courier_model import main as cm
from courier_model import recent_productivity as rp
from courier_model import staffing_corridor as sc
from courier_model.partner_grouping import load_partner_grouping
from pipeline_service.settings import Settings
from week_model import forecast as wf
from week_model import main as wm


KEYS = ["location_id", "date", "hour", "vehicle_type"]
GROUPS = ["location_id", "vehicle_type"]


@dataclass(frozen=True)
class Formula:
    scale: float
    tolerance: float

    @property
    def key(self):
        return f"scale_{self.scale:g}_minus_{self.tolerance:g}"

    @property
    def expression(self):
        return f"max(ceil({self.scale:g} * orders_per_hour / productivity - {self.tolerance:g}), 0)"


DEFAULT = Formula(1.0, 0.7)
FORMULAS = tuple(Formula(s, t) for s in (0.8, 1.0, 1.2, 1.4, 1.6) for t in (0.0, 0.3, 0.5, 0.7))


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    return value.item() if isinstance(value, np.generic) else value


def write_json(path, value):
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, default=str, allow_nan=False))


def timestamp(value):
    return wf.parse_moscow_datetime(value).normalize()


def validate_split(fit_start, fit_finish, test_start, test_finish):
    values = [timestamp(x) for x in (fit_start, fit_finish, test_start, test_finish)]
    if any(x.dayofweek != 0 for x in values):
        raise ValueError("Every boundary must be a Monday")
    fs, ff, ts, tf = values
    if not fs < ff <= ts - pd.Timedelta(days=7) or not ts < tf:
        raise ValueError("Fit labels must end before the first test week's start-minus-7 cutoff")
    return values


def formula_slots(frame, formula, *, constrained=True):
    need = frame["raw_need"].to_numpy(dtype=float)
    base = frame["fallback_slots"].to_numpy(dtype=float)
    slots = np.where(np.isfinite(need), np.maximum(np.ceil(formula.scale * need - formula.tolerance), 0), base)
    if constrained:
        slots = np.clip(slots, frame["effective_lo"].to_numpy(), frame["effective_hi"].to_numpy())
        slots = np.maximum(slots, frame["staffing_minimum"].to_numpy())
    return slots.astype(int)


def productivity_inputs(hourly, table):
    frame = hourly.copy()
    frame["location_id"] = frame.location_id.astype(str)
    frame["_day_type"] = sc.day_type_of(frame.date)
    if table.empty:
        frame["productivity"] = np.nan
    else:
        frame = frame.merge(table.rename(columns={"day_type": "_day_type"})[
            ["location_id", "vehicle_type", "time_segment", "_day_type", "productivity"]
        ], on=["location_id", "vehicle_type", "time_segment", "_day_type"], how="left", validate="many_to_one")
    frame["raw_need"] = frame.predicted_orders.fillna(0).clip(lower=0) / frame.productivity
    frame.loc[~np.isfinite(frame.raw_need), "raw_need"] = np.nan
    frame["fallback_slots"] = frame.slots_needed.astype(int)
    return frame


def select_parameters(fit, min_actual_hours=28, min_active_dates=7):
    """Only fit rows enter selection. Equal scores prefer the current formula."""
    parameters, candidates = [], []
    for (location, vehicle), group in fit.groupby(GROUPS, sort=True):
        actual = group.actual_couriers.to_numpy()
        base = formula_slots(group, DEFAULT)
        base_error = float(np.abs(base - actual).sum())
        eligible = actual.sum() >= min_actual_hours and group.loc[group.actual_couriers > 0, "date"].nunique() >= min_active_dates
        scores = []
        for formula in FORMULAS:
            predicted = formula_slots(group, formula)
            error = float(np.abs(predicted - actual).sum())
            candidates.append({"location_id": location, "vehicle_type": vehicle,
                "formula_id": formula.key, **asdict(formula), "absolute_error_hours": error,
                "understaffed_hours": float(np.maximum(actual - predicted, 0).sum()),
                "overstaffed_hours": float(np.maximum(predicted - actual, 0).sum())})
            scores.append((error, abs(formula.scale - 1.0) + abs(formula.tolerance - 0.7), formula.key, formula))
        best = min(scores, key=lambda x: x[:3])[-1] if eligible else DEFAULT
        best_error = float(np.abs(formula_slots(group, best) - actual).sum())
        parameters.append({"location_id": location, "vehicle_type": vehicle, "formula_id": best.key,
            **asdict(best), "formula": best.expression,
            "fit_actual_courier_hours": int(actual.sum()), "fit_active_dates": int(group.loc[group.actual_couriers > 0, "date"].nunique()),
            "fit_weeks": int(group.week_start.nunique()), "fit_rows": len(group),
            "fit_default_error_hours": base_error, "fit_selected_error_hours": best_error,
            "fit_improvement_pct": (100 * (base_error - best_error) / base_error) if base_error else 0,
            "selection_reason": "best_fit" if eligible else "insufficient_history_default"})
    return parameters, pd.DataFrame(candidates)


def selected_slots(frame, parameters):
    lookup = {(str(p["location_id"]), p["vehicle_type"]): Formula(p["scale"], p["tolerance"]) for p in parameters}
    result = pd.Series(index=frame.index, dtype=int)
    for key, positions in frame.groupby(GROUPS).groups.items():
        result.loc[positions] = formula_slots(frame.loc[positions], lookup.get(key, DEFAULT), constrained=False)
    return result.astype(int).to_numpy()


def comparison_metrics(frame, column):
    actual, predicted = frame.actual_couriers.to_numpy(dtype=float), frame[column].to_numpy(dtype=float)
    deficit, surplus = np.maximum(actual - predicted, 0), np.maximum(predicted - actual, 0)
    active = frame.active_comparison.to_numpy(dtype=bool)
    return {"actual_courier_hours": float(actual.sum()), "planned_courier_hours": float(predicted.sum()),
        "absolute_error_hours": float((deficit + surplus).sum()),
        "staffing_wape_pct": float((deficit + surplus).sum() / actual.sum() * 100) if actual.sum() else None,
        "understaffed_hours": float(deficit.sum()), "overstaffed_hours": float(surplus.sum()),
        "bias_pct": float((predicted.sum() - actual.sum()) / actual.sum() * 100) if actual.sum() else None,
        "active_hour_cells": int(active.sum()), "exact_active_hour_cells": int(((predicted == actual) & active).sum()),
        "exact_active_share_pct": float((predicted[active] == actual[active]).mean() * 100) if active.any() else None,
        "missing_last_courier_cells": int(((actual > 0) & (predicted == 0)).sum())}


def plan_hour_counts(plan):
    def hour_value(value):
        if isinstance(value, str) and ":" in value:
            hours, minutes = value.split(":")
            return int(hours) + int(minutes) / 60.0
        return float(value)

    records = []
    for row in plan.itertuples(index=False):
        start, finish = hour_value(row.shift_start), hour_value(row.shift_finish)
        for hour in range(24):
            overlap = min(finish, hour + 1) - max(start, hour)
            if overlap >= 0.5 - 1e-9:
                records.append({"location_id": str(row.location_id), "date": str(row.date), "hour": hour,
                    "vehicle_type": row.vehicle_type, "planned": int(row.slots_to_create)})
    if not records:
        return pd.DataFrame(columns=KEYS + ["planned"])
    return pd.DataFrame(records).groupby(KEYS, as_index=False).planned.sum()


class CapturedHourly(Exception):
    pass


class LocalExperiment:
    def __init__(self, settings, output, data_start, data_finish):
        url = make_url(settings.source_db_url)
        if url.host not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("Only a local PostgreSQL database is allowed")
        if not rp.RECENT_PRODUCTIVITY_ENABLED:
            raise ValueError("This experiment requires the production recent-productivity step")
        self.settings, self.output = settings, output
        self.engine = settings.engine()
        self.grouping = load_partner_grouping(settings.partner_mapping_path)
        self.orders = cm.load_order_vehicle_history(self.engine, cm.datetime_to_ms(data_start), cm.datetime_to_ms(data_finish))
        self.schedule = cm.load_schedule_history(self.engine, cm.datetime_to_ms(data_start), cm.datetime_to_ms(data_finish))
        self.locations = br.load_locations_metadata(self.engine)
        self.names = self.locations.set_index("location_id").location_name.to_dict()
        self.latest_order = cm.to_moscow_datetime(self.orders.delivering_at).max()
        self.totals = cm.apply_location_grouping(self.orders[["location_id", "delivering_at"]], self.grouping.location_to_planning)
        dt = cm.to_moscow_datetime(self.totals.delivering_at)
        self.totals["date"], self.totals["hour"] = dt.dt.strftime("%Y-%m-%d"), dt.dt.hour
        self.totals = self.totals.groupby(["location_id", "date", "hour"], as_index=False).size().rename(columns={"size": "orders"})
        self.contexts = {}

    def schedule_loader(self, engine, start_ms, finish_ms):
        return self.schedule.loc[(self.schedule.schedule_finish > start_ms) & (self.schedule.schedule_start < finish_ms)].copy()

    def history_loader(self, cutoff):
        def load(engine, start_ms, finish_ms):
            if finish_ms > cm.datetime_to_ms(cutoff):
                raise ValueError("A feature loader requested orders after the week-specific history cutoff")
            return self.orders.loc[(self.orders.delivering_at >= start_ms) & (self.orders.delivering_at < finish_ms)].copy()
        return load

    def actual_counts(self, start):
        finish = start + pd.Timedelta(days=7)
        schedule = cm.prepare_schedule_history(self.schedule_loader(None, cm.datetime_to_ms(start), cm.datetime_to_ms(finish)), self.grouping.location_to_planning)
        counts = sc.schedule_hour_counts(schedule, start, finish)
        counts["date"] = pd.to_datetime(counts.date).dt.strftime("%Y-%m-%d")
        return counts.rename(columns={"couriers": "actual_couriers"})

    def oracle_predictions(self, start, loader):
        cutoff = start - pd.Timedelta(days=7)
        history = loader(self.engine, cm.datetime_to_ms(cutoff - pd.Timedelta(days=60)), cm.datetime_to_ms(cutoff))
        prepared = wm.prepare_data(history[["location_id", "delivering_at"]])
        grouped = wm.apply_location_grouping(prepared, self.grouping.location_to_planning)
        segments = wf.build_forecast_location_segments(grouped)
        active = wm.active_planning_locations(grouped, cutoff)
        segments = segments.loc[segments.location_id.astype(str).isin(active)]
        rows = []
        week = self.totals.loc[self.totals.date.between(str(start.date()), str((start + pd.Timedelta(days=6)).date()))].copy()
        cats = segments.set_index("location_id").segment.to_dict()
        week = week.loc[week.location_id.isin(cats)]
        week["time_segment"] = [cm.classify_time_segment(h, cats[loc]) for loc, h in zip(week.location_id, week.hour)]
        truth = week.groupby(["location_id", "date", "time_segment"]).orders.sum().to_dict()
        for row in segments.itertuples(index=False):
            for day in pd.date_range(start, periods=7):
                for segment, hour in cm.segment_start_hours(row.segment):
                    rows.append({"location_id": str(row.location_id), "segment": row.segment, "time_segment": segment,
                        "segment_datetime": day + pd.Timedelta(hours=hour),
                        "prediction": float(truth.get((str(row.location_id), str(day.date()), segment), 0))})
        return pd.DataFrame(rows)

    def apply_oracle_hours(self, hourly, forecast):
        """Use observed hourly TOTALS, but only historical shares for transport."""
        h = hourly.copy()
        shares = forecast[["location_id", "segment_datetime", "time_segment", "auto_order_share", "bike_order_share"]].copy()
        shares["date"] = shares.segment_datetime.dt.strftime("%Y-%m-%d")
        shares = shares.melt(id_vars=["location_id", "date", "time_segment"], value_vars=["auto_order_share", "bike_order_share"], value_name="transport_share")
        shares["vehicle_type"] = shares.variable.map({"auto_order_share": cm.AUTO, "bike_order_share": cm.BIKE})
        h = h.merge(shares[["location_id", "date", "time_segment", "vehicle_type", "transport_share"]], on=["location_id", "date", "time_segment", "vehicle_type"], validate="many_to_one")
        h = h.merge(self.totals, on=["location_id", "date", "hour"], how="left", validate="many_to_one")
        h["predicted_orders"] = h.orders.fillna(0) * h.transport_share
        h["predicted_earning_pool_rub"] = h.predicted_orders * h.avg_payment_per_order_rub
        return h.drop(columns=["orders", "transport_share"])

    def prepare_week(self, start, mode):
        key = (str(start.date()), mode)
        if key in self.contexts:
            return self.contexts[key]
        directory = self.output / "weeks" / f"{start:%Y_%m_%d}" / mode
        directory.mkdir(parents=True, exist_ok=True)
        cutoff = start - pd.Timedelta(days=7)
        loader = self.history_loader(cutoff)
        with (directory / "preparation.log").open("w") as log, redirect_stdout(log), patch.object(cm, "load_schedule_history", self.schedule_loader):
            if mode == "actual_orders":
                predictions = self.oracle_predictions(start, loader)
                predictions.to_csv(directory / "orders.csv", index=False)
            else:
                predictions = wf.run_forecast(start, start + pd.Timedelta(days=7),
                    source_engine=self.engine, artifact_path=self.settings.model_artifact_path,
                    partner_mapping_path=self.settings.partner_mapping_path, history_days=60,
                    history_cutoff=cutoff, order_history_loader=loader, output_path=directory / "orders.csv")
            couriers = cm.run_courier_forecast(predictions, source_engine=self.engine,
                partner_mapping_path=self.settings.partner_mapping_path, history_cutoff=cutoff,
                order_history_loader=loader, output_dir=directory / "courier")
            context = {"week_start": str(start.date()), "mode": mode, "start": start, "cutoff": cutoff,
                "directory": directory, "loader": loader, "couriers": couriers, "predictions": predictions}
            self.execute_business(context, capture_only=True)
        self.contexts[key] = context
        return context

    def execute_business(self, context, *, parameters=None, capture_only=False):
        original = br.apply_recent_productivity_slots
        captured = {}

        def productivity(hourly, *args, **kwargs):
            if context["mode"] == "actual_orders":
                hourly = self.apply_oracle_hours(hourly, context["couriers"].forecast)
            result, table, audit = original(hourly, *args, **kwargs)
            inputs = productivity_inputs(hourly, table)
            captured["inputs"] = inputs
            if parameters is not None:
                # Align keys explicitly, as merges in production may reorder rows.
                new = inputs[KEYS].copy()
                inputs["effective_lo"], inputs["effective_hi"], inputs["staffing_minimum"] = 0, np.inf, 0
                new["_selected"] = selected_slots(inputs, parameters)
                result = result.merge(new, on=KEYS, validate="one_to_one")
                result["slots_needed"] = result.pop("_selected").astype(int)
                result["slot_demand_source"] = result.slot_demand_source.astype(str) + "+experimental_formula"
                audit = result.assign(
                    raised=lambda x: (x.slots_needed - x.slots_needed_model).clip(lower=0),
                    lowered=lambda x: (x.slots_needed_model - x.slots_needed).clip(lower=0),
                    covered=inputs.productivity.notna().to_numpy().astype(int),
                ).groupby(GROUPS, as_index=False).agg(hour_rows=("covered", "size"), rows_with_productivity=("covered", "sum"),
                    slot_hours_model=("slots_needed_model", "sum"), slot_hours_after=("slots_needed", "sum"),
                    slot_hours_raised=("raised", "sum"), slot_hours_lowered=("lowered", "sum"))
            return result, table, audit

        def capture(hourly, *args, **kwargs):
            captured["hourly"] = hourly.copy()
            raise CapturedHourly()

        patches = [patch.object(br, "apply_recent_productivity_slots", productivity),
                   patch.object(cm, "load_schedule_history", self.schedule_loader)]
        if capture_only:
            patches.append(patch.object(br, "build_business_shift_plan", capture))
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            try:
                reports = br.run_business_reports(context["couriers"].forecast,
                    source_engine=self.engine, partner_mapping_path=self.settings.partner_mapping_path,
                    partner_order_audit=context["couriers"].partner_order_audit,
                    actual_slots=context["couriers"].actual_slots, use_actual_holdout=False,
                    history_cutoff=context["cutoff"], order_history_loader=context["loader"],
                    delivery_hourly_rates=context["couriers"].debug_frames["delivery_duration_by_planning_hour"],
                    output_dir=context["directory"] / ("individual" if parameters is not None else "default"))
            except CapturedHourly:
                if not capture_only:
                    raise
                final = captured["hourly"]
                inputs = captured["inputs"]
                frame = final.merge(inputs[KEYS + ["raw_need", "fallback_slots"]], on=KEYS, validate="one_to_one")
                frame["effective_lo"] = frame.get("corridor_lo", pd.Series(0, index=frame.index)).fillna(0)
                frame["effective_hi"] = frame.get("corridor_hi", pd.Series(np.inf, index=frame.index)).fillna(np.inf)
                if "staffing_minimum" not in frame:
                    frame["staffing_minimum"] = 0
                if not np.array_equal(formula_slots(frame, DEFAULT), frame.slots_needed.to_numpy()):
                    raise AssertionError("The default candidate does not reproduce the production hourly calculation")
                frame = frame.merge(self.actual_counts(context["start"]), on=KEYS, how="left", validate="one_to_one")
                frame["actual_couriers"] = frame.actual_couriers.fillna(0).astype(int)
                frame["week_start"] = context["week_start"]
                context["fit_frame"] = frame
                frame.to_pickle(context["directory"] / "formula_inputs.pkl")
                return None
        if capture_only:
            raise AssertionError("Hourly capture did not run")
        return reports

    def evaluate_week(self, start, mode, parameters):
        context = self.prepare_week(start, mode)
        outputs = {}
        for variant, params in (("default", None), ("individual", parameters)):
            with (context["directory"] / f"{variant}.log").open("w") as log, redirect_stdout(log):
                reports = self.execute_business(context, parameters=params)
            outputs[variant] = reports
        ids = sorted(set(context["predictions"].location_id.astype(str)))
        grid = pd.MultiIndex.from_product([ids, pd.date_range(start, periods=7).strftime("%Y-%m-%d"), range(24), cm.VEHICLE_TYPES], names=KEYS).to_frame(index=False)
        grid = grid.merge(self.actual_counts(start), on=KEYS, how="left", validate="one_to_one")
        grid["actual_couriers"] = grid.actual_couriers.fillna(0).astype(int)
        raw = context["fit_frame"].copy()
        raw["raw_default"] = formula_slots(raw, DEFAULT, constrained=False)
        raw["raw_individual"] = selected_slots(raw, parameters)
        grid = grid.merge(raw[KEYS + ["raw_default", "raw_individual"]], on=KEYS, how="left", validate="one_to_one")
        for variant, reports in outputs.items():
            hourly = reports["hourly_demand_after_adjustments"]
            grid = grid.merge(hourly[KEYS + ["slots_needed"]].rename(columns={"slots_needed": f"hourly_{variant}"}), on=KEYS, how="left", validate="one_to_one")
            plan = plan_hour_counts(reports["business_shift_plan"]).rename(columns={"planned": f"shifts_{variant}"})
            grid = grid.merge(plan, on=KEYS, how="left", validate="one_to_one")
        numeric = [f"{stage}_{variant}" for stage in ("raw", "hourly", "shifts") for variant in ("default", "individual")]
        grid[numeric] = grid[numeric].fillna(0).astype(int)
        grid["week_start"], grid["input_mode"] = context["week_start"], mode
        return grid, {variant: reports["courier_hour_calibration_comparison"].to_dict("records") for variant, reports in outputs.items()}


def summarize(rows):
    summaries, locations = [], []
    for (mode, week), group in rows.groupby(["input_mode", "week_start"], sort=False):
        for stage in ("raw", "hourly", "shifts"):
            sample = group.copy()
            sample["active_comparison"] = (sample.actual_couriers > 0) | (sample[f"{stage}_default"] > 0) | (sample[f"{stage}_individual"] > 0)
            for variant in ("default", "individual"):
                summaries.append({"input_mode": mode, "week_start": week, "stage": stage, "variant": variant, **comparison_metrics(sample, f"{stage}_{variant}")})
                if stage == "shifts":
                    for (loc, vehicle), part in sample.groupby(GROUPS):
                        locations.append({"input_mode": mode, "week_start": week, "location_id": loc, "vehicle_type": vehicle, "variant": variant, **comparison_metrics(part, f"{stage}_{variant}")})
    for mode, group in rows.groupby("input_mode"):
        for stage in ("raw", "hourly", "shifts"):
            sample = group.copy()
            sample["active_comparison"] = (sample.actual_couriers > 0) | (sample[f"{stage}_default"] > 0) | (sample[f"{stage}_individual"] > 0)
            for variant in ("default", "individual"):
                summaries.append({"input_mode": mode, "week_start": "all_test_weeks", "stage": stage, "variant": variant, **comparison_metrics(sample, f"{stage}_{variant}")})
    return pd.DataFrame(summaries), pd.DataFrame(locations)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-start", default="2026-09-21")
    parser.add_argument("--fit-finish", default="2026-11-02")
    parser.add_argument("--test-start", default="2026-11-09")
    parser.add_argument("--test-finish", default="2026-11-23")
    parser.add_argument("--source-db-url", default="postgresql://courier:1337@127.0.0.1:1338/coffee")
    args = parser.parse_args(argv)
    fs, ff, ts, tf = validate_split(args.fit_start, args.fit_finish, args.test_start, args.test_finish)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    begun = time.perf_counter()
    settings = Settings(source_db_url=args.source_db_url)
    print("Loading local orders and schedules", flush=True)
    exp = LocalExperiment(settings, output, fs - pd.Timedelta(days=67), tf)
    try:
        if exp.latest_order < tf - pd.Timedelta(hours=1):
            # It is normal for the final hour to have no orders, but require a
            # record on the last day, after the usual restaurant closing time.
            if exp.latest_order < tf - pd.Timedelta(hours=4):
                raise ValueError(f"Orders do not cover the requested final test day: {exp.latest_order}")
        fit_frames = []
        for start in pd.date_range(fs, ff, freq="7D", inclusive="left"):
            print(f"Preparing fit week {start.date()} with history before {(start-pd.Timedelta(days=7)).date()}", flush=True)
            fit_frames.append(exp.prepare_week(start, "actual_orders")["fit_frame"])
        fit = pd.concat(fit_frames, ignore_index=True)
        parameters, candidates = select_parameters(fit)
        for row in parameters:
            row["location_name"] = exp.names.get(str(row["location_id"]), str(row["location_id"]))
        config = {"schema_version": 1, "experimental_only": True, "production_enabled": False,
            "fit_start": str(fs.date()), "fit_finish_exclusive": str(ff.date()),
            "first_test_history_cutoff": str((ts - pd.Timedelta(days=7)).date()),
            "test_start": str(ts.date()), "test_finish_exclusive": str(tf.date()),
            "objective": "sum absolute hourly courier-count error after corridor and staffing minimum, before shift assembly",
            "input_for_fitting": "actual hourly total orders, historical transport allocation only",
            "target": "courier_schedule start/finish, excluding confirmed no-shows, at least 30 min overlap per hour; per location presence",
            "fit_min_actual_courier_hours": 28, "fit_min_active_dates": 7,
            "default": asdict(DEFAULT), "candidates": [{"formula_id": f.key, **asdict(f)} for f in FORMULAS], "parameters": parameters,
            "model_sha256": hashlib.sha256(settings.model_artifact_path.read_bytes()).hexdigest(),
            "partner_mapping_sha256": hashlib.sha256(settings.partner_mapping_path.read_bytes()).hexdigest()}
        config_path = output / "location_formulas.json"
        write_json(config_path, config)
        config_digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
        pd.DataFrame(parameters).to_csv(output / "location_formulas.csv", index=False)
        candidates.to_csv(output / "all_fit_candidates.csv", index=False)
        fit.to_pickle(output / "fit_hourly_inputs.pkl")
        print(f"Frozen {len(parameters)} location/vehicle settings. Starting untouched test weeks", flush=True)
        results, gates = [], []
        for mode in ("actual_orders", "model_forecast"):
            for start in pd.date_range(ts, tf, freq="7D", inclusive="left"):
                print(f"Evaluating {mode} {start.date()}: default and individual formulas through production shifts", flush=True)
                rows, gate = exp.evaluate_week(start, mode, parameters)
                results.append(rows)
                gates.append({"input_mode": mode, "week_start": str(start.date()), "gate": gate})
        if hashlib.sha256(config_path.read_bytes()).hexdigest() != config_digest:
            raise AssertionError("Fitted parameters changed during test evaluation")
        rows = pd.concat(results, ignore_index=True)
        summary, locations = summarize(rows)
        locations["location_name"] = locations.location_id.map(exp.names)
        rows.to_csv(output / "test_hourly_comparison.csv", index=False)
        summary.to_csv(output / "test_summary.csv", index=False)
        locations.to_csv(output / "test_by_location.csv", index=False)
        result = {"elapsed_seconds": round(time.perf_counter()-begun, 2), "formula_config_sha256": config_digest,
            "source_latest_order": str(exp.latest_order), "fit_rows": len(fit), "parameters": len(parameters),
            "changed_parameters": sum(Formula(p["scale"],p["tolerance"]) != DEFAULT for p in parameters),
            "summary": summary.to_dict("records"), "production_candidate_gates": gates}
        write_json(output / "results.json", result)
        print(summary.loc[summary.week_start.eq("all_test_weeks")].to_string(index=False), flush=True)
        print(f"Finished in {result['elapsed_seconds']} seconds. Results: {output}", flush=True)
    finally:
        exp.engine.dispose()


if __name__ == "__main__":
    main()
