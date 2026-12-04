"""Tests for the plugin making a mutant run that ran no test a kill."""

from __future__ import annotations

from typing import Literal, cast

import collections

from _pytest import threadexception
from mutmut.mutation import trampoline

import pytest

from codedoctor.mutation import mutmut_outcome


pytest_plugins = ("pytester",)

_MODULE = """\
import pytest


@pytest.mark.skip(reason="absent")
def test_skipped():
    pass


def test_passes():
    pass


@pytest.mark.xfail(strict=True)
def test_expected_to_fail():
    raise AssertionError


def test_fails():
    raise AssertionError
"""


@pytest.mark.parametrize(
    ("mutant", "selected", "status"),
    [
        ("pkg.mod.x_f__mutmut_1", "test_skipped", 1),
        ("pkg.mod.x_f__mutmut_1", "nothing", 1),
        ("pkg.mod.x_f__mutmut_1", "test_passes", 0),
        ("pkg.mod.x_f__mutmut_1", "test_expected_to_fail", 0),
        ("pkg.mod.x_f__mutmut_1", "test_fails", 1),
        ("", "test_skipped", 0),
        ("", "nothing", 5),
        # Not ``fail``: mutmut's forced-fail run makes every mutated function in
        # the process raise, this plugin's hooks too while they are mutated.
        ("stats", "test_skipped", 0),
    ],
    ids=[
        "mutant-all-skipped",
        "mutant-none-selected",
        "mutant-passes",
        "mutant-xfails",
        "mutant-fails",
        "clean-all-skipped",
        "clean-none-selected",
        "stats-all-skipped",
    ],
)
def test_only_a_mutant_run_that_ran_no_test_fails(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    mutant: str,
    selected: str,
    status: int,
) -> None:
    pytester.makepyfile(probe_test=_MODULE)
    monkeypatch.setenv("MUTANT_UNDER_TEST", mutant)
    # The installed plugins (asyncio, randomly, xdist) are no part of a mutant run's
    # verdict, and their own warnings would land in this session.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    result = pytester.runpytest_inprocess(
        "-p",
        "codedoctor.mutation.mutmut_outcome",
        "-k",
        selected,
        "probe_test.py",
    )

    assert result.ret == status, result.outlines


_CRASHING_THREAD = """\
import threading

import pytest


def _crash():
    raise AttributeError("'NoneType' object has no attribute 'run_forever'")


# As wesearch's conftest builds a browser pool at module teardown: after ``-x``
# stops a run, pytest tears it down inside its own ``pytest_sessionfinish``.
@pytest.fixture(scope="module", autouse=True)
def pool():
    yield
    worker = threading.Thread(target=_crash)
    worker.start()
    worker.join()
"""


def test_a_mutant_run_whose_thread_crashed_is_a_kill_not_an_escape(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Measured: a mutant that crashed wesearch's browser loop thread read "suspicious".

    Pytest raised the crash out of ``pytest.main`` at cleanup, under ``-W error``
    as this repository runs, and mutmut files any exception it gets as a
    harness failure rather than the kill it was.
    """
    pytester.makeconftest(_CRASHING_THREAD)
    pytester.makepyfile(
        probe_test=(
            "def test_fails_under_the_mutant():\n"
            "    raise AttributeError\n\n\n"
            "def test_never_reached():\n"
            "    pass\n"
        ),
    )
    monkeypatch.setenv("MUTANT_UNDER_TEST", "pkg.mod.x_f__mutmut_1")
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")

    result = pytester.runpytest_inprocess(
        # Mutmut stops a mutant's run at its first failure.
        "-x",
        "-W",
        "error",
        # This session already imported the plugin, so pytest cannot rewrite it.
        "-W",
        "ignore::pytest.PytestAssertRewriteWarning",
        "-p",
        "codedoctor.mutation.mutmut_outcome",
        "probe_test.py",
    )

    assert result.ret == pytest.ExitCode.TESTS_FAILED, result.errlines[-4:]


class _Session:
    def __init__(self, exitstatus: int | pytest.ExitCode) -> None:
        self.exitstatus = exitstatus
        self.config = _StashedConfig()


class _StashedConfig:
    def __init__(self) -> None:
        self.stash = pytest.Stash()


def _report(when: Literal["setup", "call", "teardown"]) -> pytest.TestReport:
    return pytest.TestReport("t", ("t.py", 0, "t"), {}, "passed", None, when)


@pytest.mark.parametrize(
    ("mutant", "phases", "exitstatus", "finished"),
    [
        # A mutant run whose every test skipped, or that kept none, is a kill.
        (True, ["setup", "teardown"], pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED),
        (True, [], pytest.ExitCode.NO_TESTS_COLLECTED, pytest.ExitCode.TESTS_FAILED),
        # A test body ran, so pytest's verdict stands.
        (True, ["setup", "call", "teardown"], pytest.ExitCode.OK, pytest.ExitCode.OK),
        # A failing or interrupted run keeps its own status.
        (True, [], pytest.ExitCode.TESTS_FAILED, pytest.ExitCode.TESTS_FAILED),
        (True, [], pytest.ExitCode.INTERRUPTED, pytest.ExitCode.INTERRUPTED),
        # Not a mutant run: left as pytest reports it.
        (False, [], pytest.ExitCode.OK, pytest.ExitCode.OK),
        (
            False,
            [],
            pytest.ExitCode.NO_TESTS_COLLECTED,
            pytest.ExitCode.NO_TESTS_COLLECTED,
        ),
    ],
)
def test_a_mutant_run_that_ran_no_test_body_fails(
    *,
    mutant: bool,
    phases: list[Literal["setup", "call", "teardown"]],
    exitstatus: pytest.ExitCode,
    finished: pytest.ExitCode,
) -> None:
    ran = mutmut_outcome._Ran(mutant=mutant)
    session = _Session(exitstatus)

    for when in phases:
        ran.pytest_runtest_logreport(_report(when))
    ran.pytest_sessionfinish(session, exitstatus)

    assert session.exitstatus == finished


@pytest.mark.parametrize("mutant", [True, False])
def test_a_crash_left_at_session_end_fails_only_a_mutant_run(*, mutant: bool) -> None:
    ran = mutmut_outcome._Ran(mutant=mutant)
    ran.pytest_runtest_logreport(_report("call"))
    session = _Session(pytest.ExitCode.OK)
    queued = collections.deque[threadexception.ThreadExceptionMeta | BaseException](
        [RuntimeError("thread crashed")],
    )
    session.config.stash[threadexception.thread_exceptions] = queued

    ran.pytest_sessionfinish(session, pytest.ExitCode.OK)

    assert session.exitstatus == (
        pytest.ExitCode.TESTS_FAILED if mutant else pytest.ExitCode.OK
    )
    # Not a mutant run: pytest still reports the crash as it always has.
    assert len(queued) == (0 if mutant else 1)


def test_the_finish_hook_runs_after_pytest_tears_the_last_fixtures_down() -> None:
    """Measured: run first, a wesearch fixture's thread crashed after the check.

    Pytest calls a later-registered plugin's hook first, and this one registers
    at configure, ahead of the runner's teardown under ``-x``.
    """
    # Where ``pytest.hookimpl`` records its options on the function.
    options = cast(
        dict[str, object],
        getattr(mutmut_outcome._Ran.pytest_sessionfinish, "pytest_impl"),  # noqa: B009 -- No typed attribute holds them.
    )
    assert options["trylast"] is True


class _Plugins:
    def __init__(self) -> None:
        self.registered: dict[str, object] = {}

    def register(self, plugin: object, name: str) -> None:
        self.registered[name] = plugin


class _Config:
    def __init__(self) -> None:
        self.pluginmanager = _Plugins()


def test_configure_registers_a_watcher_for_the_run_under_way() -> None:
    config = _Config()

    mutmut_outcome.pytest_configure(config)

    watcher = config.pluginmanager.registered["mutmut-outcome"]
    assert isinstance(watcher, mutmut_outcome._Ran)
    # Under mutmut this is a mutant's name; under plain pytest it is empty.
    assert watcher.mutant is ("__mutmut_" in trampoline.get_mutant_under_test())
    assert watcher.any is False


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
