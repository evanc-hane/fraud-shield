import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Validated runtime configuration loaded once during app construction."""

    model_path: Path = Path("artifacts/model.joblib")
    audit_path: Path = Path("data/fraudshield-audit.db")
    environment: str = "development"
    log_level: str = "INFO"
    log_format: str = "json"
    performance_minimum_samples: int = 30

    def __post_init__(self) -> None:
        allowed_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level not in allowed_levels:
            raise ValueError(f"FRAUDSHIELD_LOG_LEVEL must be one of {sorted(allowed_levels)}")
        if self.log_format not in {"json", "console"}:
            raise ValueError("FRAUDSHIELD_LOG_FORMAT must be 'json' or 'console'")
        if not 1 <= self.performance_minimum_samples <= 1_000_000:
            raise ValueError("FRAUDSHIELD_PERFORMANCE_MINIMUM_SAMPLES must be 1..1000000")
        if not self.environment.strip():
            raise ValueError("FRAUDSHIELD_ENVIRONMENT must not be empty")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        values = environ if environ is not None else os.environ
        return cls(
            model_path=Path(values.get("FRAUDSHIELD_MODEL_PATH", "artifacts/model.joblib")),
            audit_path=Path(values.get("FRAUDSHIELD_AUDIT_DB", "data/fraudshield-audit.db")),
            environment=values.get("FRAUDSHIELD_ENVIRONMENT", "development").strip(),
            log_level=values.get("FRAUDSHIELD_LOG_LEVEL", "INFO").strip().upper(),
            log_format=values.get("FRAUDSHIELD_LOG_FORMAT", "json").strip().lower(),
            performance_minimum_samples=int(
                values.get("FRAUDSHIELD_PERFORMANCE_MINIMUM_SAMPLES", "30")
            ),
        )
