"""Pytest plugin keeping mutmut's ``stats`` phase where it can be recorded.

Mutmut's ``stats`` phase records which test reaches which function: inside every
trampoline it reads and sets a ``ContextVar`` call stack and records the hit.
Dynamo cannot trace ``ContextVar.get``, so a ``fullgraph=True`` compile of any
mutated function raises ``Unsupported`` and the whole file records no results.
While Dynamo traces, the call stack reads empty, its updates and the hit record
are skipped, and the trampoline calls the original function; the eager calls a
test makes still map it. Mutant runs are unchanged: their trampolines trace.

Nor does the phase reach a Python child a test starts: there each trampoline
hit reads mutmut's config from the child's cwd, finds none, and fails the
whole file. The phase stays in this process alone; a mutant's name, or
``fail``, still reaches the child, which runs it as this process does.

``mutated.py`` loads this with ``-p`` in each snapshot; nothing else should.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import os
import sys

from mutmut import stats
from mutmut.core import MutmutCallStack
from mutmut.mutation import trampoline


if TYPE_CHECKING:
    from collections.abc import Callable
    from contextvars import Token

    from torch import compiler
else:
    from wrapt import lazy_import

    compiler = lazy_import("torch", "compiler")


_record = stats.record_trampoline_hit
# Never imported here: torch costs ~1s per pytest start, and nothing compiles
# until the code under test imports it. Bound at the first lookup that finds
# it, so a test that later patches ``torch.compiler.is_compiling`` to exercise
# a compile-only branch cannot also hide that branch's trampolines from
# ``stats``.
_is_compiling: list[Callable[[], bool]] = []


# Never mutated: a trampoline wrapped around the bookkeeping every trampoline calls
# recurses until the stats phase dies.
def pytest_configure() -> None:  # pragma: no mutate block -- Mutating it kills stats.
    """Give every trampoline the Dynamo-traceable bookkeeping; keep ``stats`` here."""
    # Mutmut 3.10's trampoline reads both by name from its module on each call.
    trampoline.MutmutCallStack = _TraceableCallStack  # ty: ignore[invalid-assignment] -- Replacing mutmut's bookkeeping is this plugin's purpose.  # pyright: ignore[reportPrivateImportUsage] -- The trampoline's imported name is the patch site.
    trampoline.record_trampoline_hit = _record_unless_compiling  # ty: ignore[invalid-assignment] -- Replacing mutmut's bookkeeping is this plugin's purpose.  # pyright: ignore[reportPrivateImportUsage] -- The trampoline's imported name is the patch site.
    # A child imports the active mutant from the variable; this process keeps its own.
    if trampoline.get_mutant_under_test() == "stats":
        os.environ.pop("MUTANT_UNDER_TEST", None)


class _TraceableCallStack(MutmutCallStack):
    """Mutmut's call stack, empty and unchanged while Dynamo traces."""

    @classmethod
    @override
    def get(cls) -> tuple[str | None, int]:  # pragma: no mutate block -- Stats recurse.
        return (None, 0) if _compiling() else super().get()

    @classmethod
    @override
    def set(
        cls,
        value: tuple[str, int],
    ) -> (
        Token[tuple[str | None, int]] | None
    ):  # pragma: no mutate block -- Stats recurse.
        return None if _compiling() else super().set(value)


def _record_unless_compiling(
    name: str,
    caller: str | None = None,
) -> None:  # pragma: no mutate block -- Stats recurse.
    """Record a trampoline hit, unless Dynamo is tracing."""
    if not _compiling():
        _record(name, caller=caller)


def _compiling() -> bool:  # pragma: no mutate block -- A mutant here kills stats runs.
    """Return whether Dynamo is tracing; ``False`` while torch is unimported."""
    if not _is_compiling:
        if "torch" not in sys.modules:
            return False
        _is_compiling.append(compiler.is_compiling)
    return _is_compiling[0]()


# A process that imported torch first (a test module, a conftest) binds now.
_compiling()
