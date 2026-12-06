from datetime import date, datetime, time, timedelta
from math import floor
from typing import Literal, Self
from zoneinfo import ZoneInfo

from fastapi import FastAPI
import pandas as pd
from pydantic import BaseModel, model_validator
from starlette.middleware.gzip import GZipMiddleware

from courier_model.main import AUTO, BIKE
from main import run_pipeline


MOSCOW = ZoneInfo("Europe/Moscow")
MovementType = Literal["car", "foot_bicycle_motorbike"]
MOVEMENT_TYPES: dict[str, MovementType] = {
    AUTO: "car",
    BIKE: "foot_bicycle_motorbike",
}

app = FastAPI(title="FinalML")
app.add_middleware(GZipMiddleware, compresslevel=6)


class GenerateRequest(BaseModel):
    start: date
    finish: date

    @model_validator(mode="after")
    def validate_period(self) -> Self:
        if self.finish <= self.start:
            raise ValueError("finish must be after start and is exclusive")
        return self


class SlotDemand(BaseModel):
    id: int
    location_id: int
    movement_type: MovementType
    day_start_time: int
    start_time: int
    finish_time: int
    order_demand: int
    courier_demand: int


def shift_timestamp_ms(midnight: datetime, shift_time: str) -> int:
    hours, minutes = map(int, shift_time.split(":"))
    shift_datetime = midnight + timedelta(hours=hours, minutes=minutes)
    return int(shift_datetime.timestamp()) * 1000


def build_slot_demand(shift_plan: pd.DataFrame | None) -> list[SlotDemand]:
    if shift_plan is None or shift_plan.empty:
        return []

    # Different shift templates can produce the same interval in the final plan.
    grouped = shift_plan.groupby(
        ["date", "location_id", "vehicle_type", "shift_start", "shift_finish"],
        as_index=False,
    ).agg(
        order_demand=("assigned_predicted_orders_total", "sum"),
        courier_demand=("slots_to_create", "sum"),
    )
    slots = []
    for row in grouped.itertuples(index=False):
        midnight = datetime.combine(date.fromisoformat(row.date), time.min, MOSCOW)
        slots.append(SlotDemand(
            id=0,
            location_id=row.location_id,
            movement_type=MOVEMENT_TYPES[row.vehicle_type],
            day_start_time=int(midnight.timestamp()) * 1000,
            start_time=shift_timestamp_ms(midnight, row.shift_start),
            finish_time=shift_timestamp_ms(midnight, row.shift_finish),
            order_demand=floor(row.order_demand + 0.5),
            courier_demand=row.courier_demand,
        ))
    return slots


@app.post("/generate")
def generate(request: GenerateRequest) -> list[SlotDemand]:
    result = run_pipeline(request.start, request.finish)
    return build_slot_demand(result.reports.get("business_shift_plan"))
