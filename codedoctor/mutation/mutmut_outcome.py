"""Pytest plugin making a mutant run that ran no test, or crashed a thread, a kill.

Mutmut reads a mutant's verdict from pytest's exit status, and pytest exits 0
when it skips every selected test and 5 when it collects or keeps none. Either
way no test body ran, yet 0 reads as "survived". A mutant of code the
repository's own collection hook calls -- the hook that skips a test whose
resource is absent -- can skip or deselect the very tests that would catch it.
Its selected tests all ran and passed without it, so a run that ran none of
them is the mutant's doing, and fails here.

A thread that crashed after the last test started is reported at cleanup, after
the exit status is set; under ``-W error`` pytest raises it out of
``pytest.main``, and mutmut files any exception as "suspicious", a harness
failure. The selected tests pass without the mutant, so that crash is the
mutant's too, and fails here.

The clean, forced-fail, and stats runs are left as pytest reports them.

``mutated.py`` loads this with ``-p`` in each snapshot; nothing else should.
"""

from __future__ import annotations

from typing import Protocol

from _pytest import threadexception
from mutmut.mutation import trampoline

import pytest


def pytest_configure(config: _Configured) -> None:
    """Watch this session's tests.

    Args:
      config: The session's config.

    """
    mutant = "__mutmut_" in trampoline.get_mutant_under_test()
    config.pluginmanager.register(_Ran(mutant=mutant), "mutmut-outcome")


class _Registers(Protocol):
    def register(self, plugin: object, name: str) -> object: ...


class _Configured(Protocol):
    """The part of a pytest config this plugin uses."""

    @property
    def pluginmanager(self) -> _Registers: ...


class _Stashed(Protocol):
    """The part of a pytest config holding plugin state."""

    @property
    def stash(self) -> pytest.Stash: ...


class _Finished(Protocol):
    """The part of a pytest session its finish hook may rewrite."""

    exitstatus: int | pytest.ExitCode

    @property
    def config(self) -> _Stashed: ...


class _Ran:
    """Whether any test body ran this session; fails a mutant run if none did."""

    def __init__(self, *, mutant: bool) -> None:
        self.mutant = mutant
        self.any = False

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.when == "call":
            self.any = True

    @pytest.hookimpl(trylast=True)
    def pytest_sessionfinish(self, session: _Finished, exitstatus: int) -> None:
        if not self.mutant:
            return
        idle = exitstatus in {pytest.ExitCode.OK, pytest.ExitCode.NO_TESTS_COLLECTED}
        if _drained(session.config) or (idle and not self.any):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED


def _drained(config: _Stashed) -> bool:
    """Clear the thread crashes pytest queued and has not reported; return if any."""
    try:
        crashes = config.stash[threadexception.thread_exceptions]
    except KeyError:
        # ``-p no:threadexception`` queues none.
        return False
    crashed = bool(crashes)
    while crashes:
        crashes.pop()
    return crashed
