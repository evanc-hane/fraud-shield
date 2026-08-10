import json
import logging

import pytest

from fraudshield.config import Settings
from fraudshield.logging import JsonFormatter


def test_settings_load_and_normalize_environment_values(tmp_path):
    settings = Settings.from_env(
        {
            "FRAUDSHIELD_MODEL_PATH": str(tmp_path / "model.joblib"),
            "FRAUDSHIELD_AUDIT_DB": str(tmp_path / "audit.db"),
            "FRAUDSHIELD_ENVIRONMENT": "test",
            "FRAUDSHIELD_LOG_LEVEL": "debug",
            "FRAUDSHIELD_LOG_FORMAT": "console",
            "FRAUDSHIELD_PERFORMANCE_MINIMUM_SAMPLES": "12",
        }
    )
    assert settings.model_path == tmp_path / "model.joblib"
    assert settings.audit_path == tmp_path / "audit.db"
    assert settings.log_level == "DEBUG"
    assert settings.performance_minimum_samples == 12


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("FRAUDSHIELD_LOG_LEVEL", "verbose"),
        ("FRAUDSHIELD_LOG_FORMAT", "xml"),
        ("FRAUDSHIELD_PERFORMANCE_MINIMUM_SAMPLES", "0"),
    ],
)
def test_settings_reject_invalid_values(field, value):
    with pytest.raises(ValueError):
        Settings.from_env({field: value})


def test_json_formatter_emits_machine_readable_context():
    record = logging.LogRecord(
        name="fraudshield",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="request_completed",
        args=(),
        exc_info=None,
    )
    record.request_id = "request-1"
    record.duration_ms = 4.2
    event = json.loads(JsonFormatter().format(record))
    assert event["message"] == "request_completed"
    assert event["request_id"] == "request-1"
    assert event["duration_ms"] == 4.2
