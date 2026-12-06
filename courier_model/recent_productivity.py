"""Convert forecast orders to courier slots with recently observed productivity.

For each (planning location, vehicle, day type, time_segment) we measure how many
orders one courier on shift handled during the last weeks:

    productivity = orders delivered / couriers on shift

Thin cells are shrunk towards the same location/vehicle/time_segment average.
Orders enter productivity only when the same location, date, hour and vehicle
has recorded staffing. Staffed hours without orders count as idle time.
Needed slots are then ``forecast orders / productivity``. The order forecast
stays the driver (more orders -> more couriers); the fact only provides the
conversion rate. Cells without usable recent data keep the model slots.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

try:
    from . import main as cm
    from . import staffing_corridor as sc
except ImportError:
    import main as cm
    import staffing_corridor as sc


RECENT_PRODUCTIVITY_ENABLED = os.getenv("RECENT_PRODUCTIVITY_SLOTS", "1") == "1"
PRODUCTIVITY_LOOKBACK_DAYS = int(os.getenv("PRODUCTIVITY_LOOKBACK_DAYS", "28"))
# Shrinkage weight, in courier-hours, towards the time_segment average.
PRODUCTIVITY_SHRINK_COURIER_HOURS = float(
    os.getenv("PRODUCTIVITY_SHRINK_COURIER_HOURS", "8")
)
PRODUCTIVITY_MIN = float(os.getenv("RECENT_PRODUCTIVITY_MIN", "0.5"))
PRODUCTIVITY_MAX = float(os.getenv("RECENT_PRODUCTIVITY_MAX", "12"))
# slots = ceil(orders / productivity - tolerance); 0 is a plain ceil.
SLOT_CEIL_TOLERANCE = float(os.getenv("SLOT_CEIL_TOLERANCE", "0.7"))
# Cells with fewer observed courier-hours fall back to the model slots.
MIN_COURIER_HOURS = float(os.getenv("PRODUCTIVITY_MIN_COURIER_HOURS", "4"))
# A single staffed date must not define a weekday/weekend conversion rate.
MIN_OBSERVED_DATES = int(os.getenv("PRODUCTIVITY_MIN_OBSERVED_DATES", "3"))

PRODUCTIVITY_COLUMNS = [
    "location_id", "vehicle_type", "time_segment", "day_type", "productivity",
    "orders", "courier_hours", "observed_dates", "observed_hour_cells",
    "source_orders", "orders_without_staffing", "overall_orders",
    "overall_courier_hours", "overall_observed_dates", "productivity_source",
]


def load_recent_orders_by_hour(
    forecast_start, location_to_planning, *, source_engine=None, order_history_loader=None,
    lookback_days=None,
):
    lookback_days = PRODUCTIVITY_LOOKBACK_DAYS if lookback_days is None else lookback_days
    start, finish = sc.lookback_window(forecast_start, lookback_days)
    engine = cm.build_engine() if source_engine is None else source_engine
    load_history = cm.load_order_vehicle_history if order_history_loader is None else order_history_loader
    orders = load_history(
        engine,
        cm.datetime_to_ms(start),
        cm.datetime_to_ms(finish),
    )
    columns = ["location_id", "date", "hour", "vehicle_type", "orders"]
    if orders.empty:
        return pd.DataFrame(columns=columns)
    orders = cm.apply_location_grouping(orders, location_to_planning)
    moscow = cm.to_moscow_datetime(orders[cm.TIMESTAMP_COLUMN])
    frame = pd.DataFrame(
        {
            "location_id": orders[cm.LOCATION_COLUMN].astype(str),
            "date": moscow.dt.tz_localize(None).dt.normalize(),
            "hour": moscow.dt.hour,
            "vehicle_type": orders["vehicle"].map(cm.vehicle_to_type),
        }
    ).dropna()
    return (
        frame.groupby(["location_id", "date", "hour", "vehicle_type"])
        .size()
        .reset_index(name="orders")
    )


def build_productivity_table(orders_hourly, couriers_hourly, hour_segments, lookback_dates):
    """Estimate productivity from orders and staffing in the SAME hourly cells.

    Sparse order counts are joined to staffed hours before any period-level
    aggregation. Unstaffed orders are audited, not used as evidence of speed.
    Reliable day types are shrunk towards the cleaned all-days estimate. Thin
    day types use that estimate directly. If it is also thin, keep model slots.
    """
    dates = pd.DatetimeIndex(lookback_dates)
    if dates.tz is not None:
        dates = dates.tz_convert("Europe/Moscow").tz_localize(None)
    dates = dates.normalize().unique()
    if dates.empty or hour_segments.empty:
        return pd.DataFrame(columns=PRODUCTIVITY_COLUMNS)
    date_day_type = pd.Series(sc.day_type_of(dates), index=dates)
    hour_keys = ["location_id", "date", "hour", "vehicle_type"]
    keys = ["location_id", "vehicle_type", "time_segment"]
    group_keys = keys + ["day_type"]

    def normalize(frame, value):
        if frame is None or frame.empty:
            return pd.DataFrame(columns=hour_keys + [value])
        frame = frame[hour_keys + [value]].copy()
        frame["location_id"] = frame["location_id"].map(cm.normalize_location_id)
        day = pd.to_datetime(frame["date"])
        if day.dt.tz is not None:
            day = day.dt.tz_convert("Europe/Moscow").dt.tz_localize(None)
        frame["date"] = day.dt.normalize()
        frame["hour"] = frame["hour"].astype(int)
        frame = frame.loc[frame["date"].isin(dates)]
        return frame.groupby(hour_keys, as_index=False)[value].sum()

    orders = normalize(orders_hourly, "orders")
    couriers = normalize(couriers_hourly, "couriers")
    if orders.empty and couriers.empty:
        return pd.DataFrame(columns=PRODUCTIVITY_COLUMNS)
    observations = orders.merge(couriers, on=hour_keys, how="outer", validate="one_to_one")
    observations[["orders", "couriers"]] = observations[["orders", "couriers"]].fillna(0.0)
    segments = hour_segments[["location_id", "hour", "time_segment"]].copy()
    segments["location_id"] = segments["location_id"].map(cm.normalize_location_id)
    segments["hour"] = segments["hour"].astype(int)
    segments = segments.drop_duplicates()
    observations = observations.merge(segments, on=["location_id", "hour"], how="inner", validate="many_to_one")
    if observations.empty:
        return pd.DataFrame(columns=PRODUCTIVITY_COLUMNS)
    observations["day_type"] = observations["date"].map(date_day_type)
    staffed = observations["couriers"] > 0
    observations["matched_orders"] = observations["orders"].where(staffed, 0.0)
    observations["orders_without_staffing"] = observations["orders"].where(~staffed, 0.0)
    observations["observed_date"] = observations["date"].where(staffed)
    observations["observed_hour_cell"] = staffed.astype(int)
    totals = observations.groupby(group_keys, as_index=False).agg(
        orders=("matched_orders", "sum"), courier_hours=("couriers", "sum"),
        observed_dates=("observed_date", "nunique"), observed_hour_cells=("observed_hour_cell", "sum"),
        source_orders=("orders", "sum"), orders_without_staffing=("orders_without_staffing", "sum"),
    )
    # Include absent day types so a clean all-days prior can cover them too.
    by_day = observations[keys].drop_duplicates().merge(
        pd.DataFrame({"day_type": pd.unique(date_day_type)}), how="cross",
    ).merge(totals, on=group_keys, how="left", validate="one_to_one")
    numeric = ["orders", "courier_hours", "observed_dates", "observed_hour_cells", "source_orders", "orders_without_staffing"]
    by_day[numeric] = by_day[numeric].fillna(0.0)
    # Weekday and weekend dates are disjoint, so their date counts add exactly.
    overall = by_day.groupby(keys, as_index=False)[["orders", "courier_hours", "observed_dates"]].sum()
    overall["overall_productivity"] = np.where(
        overall["courier_hours"] > 0,
        overall["orders"] / overall["courier_hours"].replace(0, np.nan),
        np.nan,
    )
    table = by_day.merge(
        overall.rename(
            columns={"orders": "overall_orders", "courier_hours": "overall_courier_hours",
                     "observed_dates": "overall_observed_dates"}
        ),
        on=keys,
        how="left",
    )
    k = PRODUCTIVITY_SHRINK_COURIER_HOURS
    prior = table["overall_productivity"]
    shrunk = (table["orders"] + k * prior) / (table["courier_hours"] + k)
    overall_usable = (
        table["overall_courier_hours"].ge(MIN_COURIER_HOURS)
        & table["overall_observed_dates"].ge(MIN_OBSERVED_DATES)
        & prior.notna()
    )
    day_usable = table["courier_hours"].ge(MIN_COURIER_HOURS) & table["observed_dates"].ge(MIN_OBSERVED_DATES)
    table["productivity"] = shrunk.where(day_usable, prior).where(overall_usable).clip(PRODUCTIVITY_MIN, PRODUCTIVITY_MAX)
    table["productivity_source"] = np.select(
        [overall_usable & day_usable, overall_usable],
        ["day_type_smoothed", "location_all_days"], default="model_fallback",
    )
    return table[PRODUCTIVITY_COLUMNS]


def apply_recent_productivity(hourly_df, table):
    """Replace ``slots_needed`` by each hour's orders / recent segment productivity."""
    if hourly_df.empty or table is None or table.empty:
        return hourly_df, pd.DataFrame()
    hourly = hourly_df.copy()
    hourly["location_id"] = hourly["location_id"].astype(str)
    hourly["_day_type"] = sc.day_type_of(hourly["date"])
    keyed = table.rename(columns={"day_type": "_day_type"})
    hourly = hourly.merge(
        keyed[["location_id", "vehicle_type", "time_segment", "_day_type", "productivity"]],
        on=["location_id", "vehicle_type", "time_segment", "_day_type"],
        how="left",
    )
    has = hourly["productivity"].notna()
    need = hourly["predicted_orders"].fillna(0.0).clip(lower=0) / hourly["productivity"]
    new_slots = np.ceil(need - SLOT_CEIL_TOLERANCE).clip(lower=0)

    original = hourly["slots_needed"].astype(int)
    hourly["slots_needed_model"] = original
    hourly["slots_needed"] = np.where(has, new_slots, original).astype(int)
    changed = hourly["slots_needed"] != hourly["slots_needed_model"]
    if "slot_demand_source" in hourly.columns:
        hourly.loc[changed, "slot_demand_source"] = (
            hourly.loc[changed, "slot_demand_source"].astype(str) + "+recent_productivity"
        )
    audit = (
        hourly.assign(
            raised=np.where(hourly["slots_needed"] > hourly["slots_needed_model"],
                            hourly["slots_needed"] - hourly["slots_needed_model"], 0),
            lowered=np.where(hourly["slots_needed"] < hourly["slots_needed_model"],
                             hourly["slots_needed_model"] - hourly["slots_needed"], 0),
            covered=has.astype(int),
        )
        .groupby(["location_id", "vehicle_type"], as_index=False)
        .agg(
            hour_rows=("covered", "size"),
            rows_with_productivity=("covered", "sum"),
            slot_hours_model=("slots_needed_model", "sum"),
            slot_hours_after=("slots_needed", "sum"),
            slot_hours_raised=("raised", "sum"),
            slot_hours_lowered=("lowered", "sum"),
        )
    )
    return hourly.drop(columns=["_day_type", "productivity"]), audit
