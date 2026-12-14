"""Tests for the Dynamo-traceable trampoline plugin.

Skipped where torch is absent: the plugin exists for projects that compile with
it, and one without it has nothing for Dynamo to trace. No test here traces: a
trace costs seconds, so what a real one does is recorded in ``testdata``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from importlib import util
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Final, cast

import os
import sys

from mutmut import configuration, stats
from mutmut.core import MutmutCallStack
from mutmut.mutation import trampoline
from mutmut.mutation.file_mutation import mutate_file_contents
from treekle import json_loads

import pytest

from codedoctor.mutation import mutmut_dynamo


_CWD: Final[Path] = Path(__file__).resolve().parent

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


TRACE: Final = _CWD / "testdata" / "dynamo_stats_trace.json"
"""What a stats-phase trampoline saw under a real ``fullgraph`` trace, then eagerly.

Recorded from ``torch.compile(shift, fullgraph=True, backend="eager")`` with the
plugin installed and its compile check reading ``torch.compiler.is_compiling``.
"""

pytestmark = pytest.mark.skipif(
    util.find_spec("torch") is None,
    reason="torch is not installed",
)


@pytest.fixture
def stats_phase(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[ModuleType]:
    """Yield a mutated module whose trampolines record, as the stats phase runs it.

    A trampoline hit reads mutmut's config from the cwd, so the module's project is
    the cwd.
    """
    source = tmp_path / "mod.py"
    source.write_text("def shift(x):\n    return x + 1\n")
    (tmp_path / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["."]\n')
    monkeypatch.chdir(tmp_path)
    _active(monkeypatch, "stats")
    configuration.reset_config()
    code = mutate_file_contents(str(source), source.read_text()).code
    module = ModuleType("pkg.mod")
    exec(compile(code, str(source), "exec"), module.__dict__)  # noqa: S102 -- mutmut's own output, as its snapshot imports it.
    yield module
    configuration.reset_config()


@dataclass(frozen=True, kw_only=True, slots=True)
class Phase:
    """What a stats-phase trampoline saw over one phase of calls.

    Attributes:
      is_compiling: Each answer the plugin's compile check gave, in order.
      hits: Each function the stats bookkeeping recorded, in order.

    """

    is_compiling: list[bool] = field(default_factory=list)
    hits: list[str] = field(default_factory=list)


def test_a_trampoline_replays_the_recorded_dynamo_trace(
    stats_phase: ModuleType,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay what a real ``fullgraph`` trace and an eager call showed the trampoline.

    While Dynamo traces, the bookkeeping, a ``ContextVar`` Dynamo cannot trace,
    reads empty and records nothing; the eager call after records the hit.
    """
    recorded = json_loads(TRACE.read_text(), dict[str, Phase])
    answers = iter(
        [answer for phase in recorded.values() for answer in phase.is_compiling],
    )
    seen = Phase()

    def is_compiling() -> bool:
        value = next(answers)
        seen.is_compiling.append(value)
        return value

    def record(name: str, caller: str | None = None) -> None:
        del caller
        seen.hits.append(name)

    monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [is_compiling])
    monkeypatch.setattr(mutmut_dynamo, "_record", record)
    mutmut_dynamo.pytest_configure()
    shift = cast("Callable[[int], int]", stats_phase.shift)
    for name, phase in recorded.items():
        assert shift(1) == 2
        assert seen == phase, name
        for part in (seen.is_compiling, seen.hits):
            part.clear()


def test_a_patched_is_compiling_does_not_hide_stats(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import compiler  # noqa: PLC0415 -- optional; see the module docstring.

    hits: list[str] = []

    def record(name: str, caller: str | None = None) -> None:
        del caller
        hits.append(name)

    monkeypatch.setattr(mutmut_dynamo, "_record", record)
    # Bound before the patch, as the plugin's import does once torch is loaded.
    monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [compiler.is_compiling])
    monkeypatch.setattr(compiler, "is_compiling", lambda: True)

    mutmut_dynamo._record_unless_compiling("pkg.mod.x_shift")

    assert hits == ["pkg.mod.x_shift"]


def test_the_stats_phase_is_kept_from_a_child_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A child records nothing, and finds no mutmut config from its own cwd."""
    _active(monkeypatch, "stats")
    mutmut_dynamo.pytest_configure()

    assert os.environ.get("MUTANT_UNDER_TEST") is None
    assert trampoline.get_mutant_under_test() == "stats"


def test_compiling_is_false_without_importing_torch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [])
    monkeypatch.delitem(sys.modules, "torch", raising=False)

    assert mutmut_dynamo._compiling() is False
    assert mutmut_dynamo._is_compiling == []
    assert "torch" not in sys.modules


def test_compiling_binds_torchs_own_check_at_the_first_lookup_that_finds_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch import compiler  # noqa: PLC0415 -- optional; see the module docstring.

    monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [])

    assert mutmut_dynamo._compiling() is False
    assert mutmut_dynamo._is_compiling == [compiler.is_compiling]


@pytest.mark.parametrize("name", ["", "fail", "loop.mod.x_f__mutmut_1"])
def test_a_child_still_runs_the_mutant_or_failure_under_test(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
) -> None:
    _active(monkeypatch, name)
    mutmut_dynamo.pytest_configure()

    assert os.environ.get("MUTANT_UNDER_TEST") == name


def test_a_trace_reads_an_empty_call_stack_and_changes_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """While Dynamo traces, the stack reads empty and a push leaves it as it was."""
    stack = mutmut_dynamo._TraceableCallStack
    token = MutmutCallStack.set(("pkg.mod.x_outer", 1))
    try:
        monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [lambda: True])
        traced = (stack.get(), stack.set(("pkg.mod.x_inner", 2)))
        monkeypatch.setattr(mutmut_dynamo, "_is_compiling", [lambda: False])
        eager = stack.get()
    finally:
        MutmutCallStack.reset(token)

    assert traced == ((None, 0), None)
    assert eager == ("pkg.mod.x_outer", 1)


def _active(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Make ``name`` the active mutant as mutmut does, and undo the plugin after."""
    # Mutmut 3.10 reads the active mutant from its module, set with the variable.
    monkeypatch.setattr(trampoline, "_mutant_under_test", name)
    monkeypatch.setenv("MUTANT_UNDER_TEST", name)
    monkeypatch.setattr(trampoline, "MutmutCallStack", MutmutCallStack)
    monkeypatch.setattr(
        trampoline,
        "record_trampoline_hit",
        stats.record_trampoline_hit,
    )


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
