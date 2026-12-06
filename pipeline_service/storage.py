"""Transactional run/stage snapshots; bulk JSONB rows retain every debug frame."""

from datetime import datetime, timezone
import json

import pandas as pd
from sqlalchemy import (MetaData, Table, Column, String, Integer, Float, DateTime,
                        JSON, ForeignKey, ForeignKeyConstraint, CheckConstraint,
                        Index, select, insert, update)
from sqlalchemy.dialects.postgresql import JSONB


metadata = MetaData()
json_type = JSON().with_variant(JSONB(), "postgresql")
versions = Table("pipeline_schema_versions", metadata, Column("version", Integer, primary_key=True))
runs = Table(
    "pipeline_runs", metadata,
    Column("run_id", String(36), primary_key=True),
    Column("status", String(16), nullable=False),
    Column("current_stage", String(16)),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)),
    Column("elapsed_seconds", Float),
    Column("parameters", json_type, nullable=False),
    Column("summary", json_type), Column("error", json_type),
    CheckConstraint("status IN ('running', 'completed', 'failed')"),
)
stages = Table(
    "pipeline_stages", metadata,
    Column("run_id", String(36), ForeignKey("pipeline_runs.run_id", ondelete="CASCADE"), primary_key=True),
    Column("stage", String(16), primary_key=True),
    Column("status", String(16), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True)), Column("elapsed_seconds", Float),
    CheckConstraint("status IN ('running', 'completed', 'skipped', 'failed')"),
)
frames = Table(
    "pipeline_frames", metadata,
    Column("run_id", String(36), primary_key=True),
    Column("name", String(128), primary_key=True),
    Column("stage", String(16), nullable=False),
    Column("row_count", Integer, nullable=False),
    Column("columns", json_type, nullable=False), Column("dtypes", json_type, nullable=False),
    ForeignKeyConstraint(["run_id", "stage"], ["pipeline_stages.run_id", "pipeline_stages.stage"], ondelete="CASCADE"),
)
rows = Table(
    "pipeline_frame_rows", metadata,
    Column("run_id", String(36), primary_key=True),
    Column("frame_name", String(128), primary_key=True),
    Column("row_number", Integer, primary_key=True),
    Column("location_id", String(128)), Column("business_date", String(10)),
    Column("hour", Integer), Column("vehicle_type", String(32)),
    Column("payload", json_type, nullable=False),
    ForeignKeyConstraint(["run_id", "frame_name"], ["pipeline_frames.run_id", "pipeline_frames.name"], ondelete="CASCADE"),
)
Index("ix_pipeline_runs_status_started", runs.c.status, runs.c.started_at)
Index("ix_pipeline_frames_stage", frames.c.run_id, frames.c.stage)
Index("ix_pipeline_rows_location_date", rows.c.run_id, rows.c.frame_name, rows.c.location_id, rows.c.business_date)


def utcnow():
    return datetime.now(timezone.utc)


class ResultStore:
    def __init__(self, engine, batch_size=1000):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.engine = engine
        self.batch_size = batch_size

    def initialize(self):
        """Explicit, idempotent schema v1 installation, never on the source DB."""
        with self.engine.begin() as conn:
            if self.engine.dialect.name == "postgresql":
                conn.exec_driver_sql("SELECT pg_advisory_xact_lock(701193513)")
            metadata.create_all(conn)
            installed = conn.execute(select(versions.c.version)).scalars().all()
            if not installed:
                conn.execute(insert(versions).values(version=1))
            elif installed != [1]:
                raise RuntimeError(f"Unsupported results schema version: {installed}")

    def create_run(self, run_id, parameters):
        with self.engine.begin() as conn:
            conn.execute(insert(runs).values(run_id=run_id, status="running", started_at=utcnow(), parameters=parameters))

    def start_stage(self, run_id, stage):
        with self.engine.begin() as conn:
            changed = conn.execute(update(runs).where(runs.c.run_id == run_id, runs.c.status == "running").values(current_stage=stage))
            if changed.rowcount != 1:
                raise RuntimeError("Run is missing or already terminal")
            conn.execute(insert(stages).values(run_id=run_id, stage=stage, status="running", started_at=utcnow()))

    def finish_stage(self, run_id, stage, dataframes, elapsed_seconds, *, skipped=False):
        # Metadata, all row batches and the completed marker commit together.
        with self.engine.begin() as conn:
            changed = conn.execute(update(stages).where(
                stages.c.run_id == run_id, stages.c.stage == stage, stages.c.status == "running"
            ).values(status="skipped" if skipped else "completed", finished_at=utcnow(), elapsed_seconds=elapsed_seconds))
            if changed.rowcount != 1:
                raise RuntimeError("Stage is missing or already terminal")
            for name, frame in dataframes.items():
                name = f"{stage}/{name}"
                conn.execute(insert(frames).values(
                    run_id=run_id, name=name, stage=stage, row_count=len(frame),
                    columns=list(frame.columns), dtypes={str(col): str(dtype) for col, dtype in frame.dtypes.items()},
                ))
                # pandas normalizes NaN/NaT/Infinity to JSON null and timestamps to ISO.
                records = json.loads(frame.to_json(orient="records", date_format="iso", date_unit="us", double_precision=15))
                date_column = "date" if "date" in frame else "segment_datetime" if "segment_datetime" in frame else None
                if date_column is not None:
                    # JSON timestamps are UTC, but planning dates are Moscow dates.
                    dates = pd.to_datetime(frame[date_column], utc=True, errors="coerce", format="mixed").dt.tz_convert("Europe/Moscow")
                    business_dates = dates.dt.strftime("%Y-%m-%d").where(dates.notna(), None).tolist()
                else:
                    business_dates = [None] * len(frame)
                for offset in range(0, len(records), self.batch_size):
                    batch = []
                    for number, record in enumerate(records[offset:offset + self.batch_size], offset):
                        batch.append({"run_id": run_id, "frame_name": name, "row_number": number,
                                      "location_id": str(record["location_id"]) if record.get("location_id") is not None else None,
                                      "business_date": business_dates[number],
                                      "hour": record.get("hour"), "vehicle_type": record.get("vehicle_type"),
                                      "payload": record})
                    conn.execute(insert(rows), batch)

    def complete_run(self, run_id, elapsed_seconds, summary):
        with self.engine.begin() as conn:
            completed = dict(conn.execute(select(stages.c.stage, stages.c.status).where(stages.c.run_id == run_id)).all())
            if set(completed) != {"orders", "couriers", "shifts"} or any(s not in {"completed", "skipped"} for s in completed.values()):
                raise RuntimeError("Cannot publish a run before all three stages finish")
            changed = conn.execute(update(runs).where(runs.c.run_id == run_id, runs.c.status == "running").values(
                status="completed", finished_at=utcnow(), elapsed_seconds=elapsed_seconds, summary=summary))
            if changed.rowcount != 1:
                raise RuntimeError("Run is missing or already terminal")

    def fail_run(self, run_id, elapsed_seconds, error):
        with self.engine.begin() as conn:
            conn.execute(update(stages).where(stages.c.run_id == run_id, stages.c.status == "running").values(status="failed", finished_at=utcnow()))
            conn.execute(update(runs).where(runs.c.run_id == run_id, runs.c.status == "running").values(
                status="failed", finished_at=utcnow(), elapsed_seconds=elapsed_seconds, error=error))

    def get_run(self, run_id):
        with self.engine.connect() as conn:
            value = conn.execute(select(runs).where(runs.c.run_id == run_id)).mappings().first()
            return dict(value) if value else None

    def get_frame(self, run_id, name, *, stage=None):
        with self.engine.connect() as conn:
            names = [f"{stage}/{name}"] if stage else [name, *(f"{key}/{name}" for key in ("orders", "couriers", "shifts"))]
            record = conn.execute(select(frames.c.name, frames.c.columns).where(
                frames.c.run_id == run_id, frames.c.name.in_(names)
            )).one()
            name, columns = record
            payloads = conn.execute(select(rows.c.payload).where(rows.c.run_id == run_id, rows.c.frame_name == name).order_by(rows.c.row_number)).scalars().all()
            return pd.DataFrame(payloads, columns=columns)
