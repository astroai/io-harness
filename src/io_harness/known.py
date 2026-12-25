"""A plugin for pytest: known failures do not count, new ones do.

    python -m pytest -p io_harness.known --known FILE

It is for the tests of another version, or of another library, of which some cannot pass. FILE lists their names, as
pytest prints them, one in each line, and lines with # are remarks. All tests run. The exit status is 0 when nothing
fails that is not in the list. It also names what is in the list and passes, so that the list can shrink.
"""

from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption("--known", type=Path, required=True, metavar="FILE", help="the tests that are known to fail")


def pytest_configure(config):
    config.pluginmanager.register(Known(config.getoption("known")), "known failures")


class Known:
    def __init__(self, file):
        lines = file.read_text().splitlines()
        self.known = {line.strip() for line in lines if line.strip() and not line.startswith("#")}
        self.failed, self.passed = set(), set()

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.failed.add(report.nodeid)
        elif report.when == "call" and report.passed:
            self.passed.add(report.nodeid)

    def pytest_collectreport(self, report):
        if report.failed:  # a file that cannot be imported
            self.failed.add(report.nodeid)

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus == pytest.ExitCode.TESTS_FAILED and not self.failed - self.known:
            session.exitstatus = pytest.ExitCode.OK

    def pytest_terminal_summary(self, terminalreporter):
        write = terminalreporter.write_line
        new, better = sorted(self.failed - self.known), sorted(self.passed & self.known - self.failed)
        write(f"{len(self.failed & self.known)} known failures, {len(new)} new, {len(better)} that pass by now")
        for name in better:
            write(f"PASSES {name}")
        for name in new:
            write(f"NEW FAILURE {name}")
