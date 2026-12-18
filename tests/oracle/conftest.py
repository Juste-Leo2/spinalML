import os

import pytest

from oracle_utils import flush_metrics_reports, mark_case_xfail, reset_metrics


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


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" and report.skipped and hasattr(report, "wasxfail"):
        case_id = item.callspec.id if hasattr(item, "callspec") else None
        if case_id:
            mark_case_xfail(case_id, str(report.wasxfail))


def pytest_sessionfinish(session, exitstatus):
    flush_metrics_reports()
