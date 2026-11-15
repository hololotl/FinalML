from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.engine import make_url


PROJECT_DIR = Path(__file__).resolve().parent.parent


def _path(env, name, default):
    path = Path(env.get(name) or default).expanduser()
    return (PROJECT_DIR / path).resolve() if not path.is_absolute() else path.resolve()


@dataclass(frozen=True)
class Settings:
    source_db_url: str = field(repr=False)
    results_db_url: str | None = field(default=None, repr=False)
    output_root: Path = PROJECT_DIR / "pipeline_runs"
    model_artifact_path: Path = PROJECT_DIR / "week_model/res/week_model_artifact.pkl"
    partner_mapping_path: Path = PROJECT_DIR / "courier_model/partner_donor_map.csv"
    payment_report_path: Path = PROJECT_DIR / "courier_model/orders_payment_report.csv"
    delivery_duration_path: Path = PROJECT_DIR / "courier_model/res/delivery_duration/delivery_duration_by_planning_time_segment.csv"
    delivery_hourly_path: Path = PROJECT_DIR / "courier_model/res/delivery_duration/delivery_duration_by_planning_hour.csv"
    forecast_history_days: int = 60
    connect_timeout_seconds: int = 10
    statement_timeout_ms: int = 60_000
    results_batch_size: int = 1000

    @classmethod
    def from_env(cls, env=None):
        env = os.environ if env is None else env
        settings = cls(
            source_db_url=env.get("SOURCE_DB_URL") or env.get("DB_URL") or "postgresql://courier:1337@localhost:1338/coffee",
            results_db_url=env.get("RESULTS_DB_URL") or None,
            output_root=_path(env, "PIPELINE_OUTPUT_ROOT", "pipeline_runs"),
            model_artifact_path=_path(env, "WEEK_MODEL_ARTIFACT_PATH", "week_model/res/week_model_artifact.pkl"),
            partner_mapping_path=_path(env, "PARTNER_DONOR_MAP_PATH", "courier_model/partner_donor_map.csv"),
            payment_report_path=_path(env, "ORDERS_PAYMENT_REPORT_PATH", "courier_model/orders_payment_report.csv"),
            delivery_duration_path=_path(env, "DELIVERY_DURATION_PATH", "courier_model/res/delivery_duration/delivery_duration_by_planning_time_segment.csv"),
            delivery_hourly_path=_path(env, "DELIVERY_DURATION_HOURLY_PATH", "courier_model/res/delivery_duration/delivery_duration_by_planning_hour.csv"),
            forecast_history_days=int(env.get("FORECAST_HISTORY_DAYS", "60")),
            connect_timeout_seconds=int(env.get("DB_CONNECT_TIMEOUT_SECONDS", "10")),
            statement_timeout_ms=int(env.get("DB_STATEMENT_TIMEOUT_MS", "60000")),
            results_batch_size=int(env.get("RESULTS_BATCH_SIZE", "1000")),
        )
        settings.validate()
        return settings

    def validate(self):
        for value in (self.forecast_history_days, self.connect_timeout_seconds, self.statement_timeout_ms, self.results_batch_size):
            if value <= 0:
                raise ValueError("Limits, timeouts and batch size must be positive")
        source = make_url(self.source_db_url)
        if source.get_backend_name() != "postgresql":
            raise ValueError("SOURCE_DB_URL must use PostgreSQL")
        if self.results_db_url:
            results = make_url(self.results_db_url)
            if results.get_backend_name() != "postgresql":
                raise ValueError("RESULTS_DB_URL must use PostgreSQL")
            def identity(url):
                host = "localhost" if url.host in {"localhost", "127.0.0.1", "::1"} else url.host
                return host, url.port or 5432, url.database
            if identity(source) == identity(results):
                raise ValueError("Source and results databases must be separate")

    def engine(self, *, results=False):
        url = self.results_db_url if results else self.source_db_url
        if not url:
            raise ValueError("RESULTS_DB_URL is required for database persistence")
        engine = create_engine(
            url, pool_pre_ping=True, hide_parameters=True,
            connect_args={"connect_timeout": self.connect_timeout_seconds,
                          "options": f"-c statement_timeout={self.statement_timeout_ms}"},
        )
        return engine if results else engine.execution_options(postgresql_readonly=True)

    def snapshot(self):
        """Resolved inputs, without connection strings or credentials."""
        inputs = {}
        for name in ("model_artifact_path", "partner_mapping_path", "payment_report_path",
                     "delivery_duration_path", "delivery_hourly_path"):
            path = Path(getattr(self, name))
            digest = hashlib.sha256()
            if path.is_file():
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                checksum = digest.hexdigest()
            else:
                checksum = None
            inputs[name] = {"path": str(path), "sha256": checksum}
        return {"inputs": inputs, "forecast_history_days": self.forecast_history_days,
                "connect_timeout_seconds": self.connect_timeout_seconds,
                "statement_timeout_ms": self.statement_timeout_ms,
                "results_batch_size": self.results_batch_size}

    def safe_error(self, error):
        message = str(error)
        for url in (self.source_db_url, self.results_db_url):
            if url:
                message = message.replace(url, "[database]")
                password = make_url(url).password
                if password:
                    message = message.replace(password, "[redacted]")
        return {"type": type(error).__name__, "message": message[:2000]}
