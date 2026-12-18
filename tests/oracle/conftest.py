import os

from oracle_utils import flush_metrics_reports, reset_metrics


def pytest_addoption(parser):
    parser.addoption(
        "--strict-oracle",
        action="store_true",
        default=False,
        help="Enforce 0 ULP / 0.0 tolerance across all ops (including BF16).",
    )


def pytest_sessionstart(session):
    reset_metrics()
    if session.config.getoption("--strict-oracle"):
        os.environ["SPINALML_ORACLE_STRICT"] = "1"


def pytest_sessionfinish(session, exitstatus):
    flush_metrics_reports()
