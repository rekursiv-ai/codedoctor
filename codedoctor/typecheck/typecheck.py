"""Run one type checker once over the files pre-commit hands its spool.

Each checker resolves its own scope independently, so per-hook overrides
never inherit another checker's selection. Every checker drops what
``[tool.pyrefly] project-excludes`` names.

Checkers:
  ty-check       ty over the spooled files, minus the project's excludes.
  pyrefly-check  pyrefly over its spool at its resolved scope.
  basedpyright   basedpyright over its spool at its resolved scope.

Examples:
  python -m codedoctor.gate spool ty-check a.py b.py
  python -m codedoctor.typecheck ty-check

"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

import argparse
import shutil
import sys

from codedoctor.gate import gate
from codedoctor.lib import sidecars
from codedoctor.lib.worker_count import capped_workers
from codedoctor.typecheck import scope


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


def main() -> int:
    """Run one checker over its spool.

    Returns:
      exit_code: The checker's.

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    flags = _parse_args(parser)
    return flags.handler(flags, gate.context())


def typecheck(
    name: str,
    *,
    context: gate.Context,
    dependents: str | None,
    fixer: str | None,
) -> int:
    """Run type checker ``name`` once over its spool.

    Args:
      name: ``ty-check``, ``pyrefly-check`` or ``basedpyright``.
      context: What the gate reads and runs.
      dependents: Module whose CLI widens files under affected:N scope;
        None retains sidecars without a graph.
      fixer: Module that runs the checker and deletes each unnecessary
        ``assert isinstance``; None runs the checker alone.

    Returns:
      exit_code: The checker's; 0 when skipped or nothing to check; 1 when its
        spool was never written.

    """
    spooled = gate.drained(name, context=context)
    if spooled is None:
        return gate.unspooled(name)
    count = gate.workers(name, environ=context.environ)
    files = _typechecked(
        context,
        files=spooled,
        dependents=dependents,
        workers=count,
        depth=gate.scope(name, environ=context.environ),
    )
    if not files:
        return 0
    if name == "basedpyright":
        # Each thread is a node process analysing the whole import closure. On a
        # 124-thread host, 81 files took 8.9 s and 10.3 GiB at 23 threads, ~9.9 s
        # and 6.4 GiB at 10-12, 10.9 s and 4.0 GiB at 5; 136 files ran as fast
        # at 17 as at 23. Pyrefly's threads share one heap.
        count = capped_workers(count, units=len(files), per_worker=8)
    if fixer is not None:
        # Asked whenever the fixer can run it, ``SKIP`` or not: skipping its hook
        # once let the fixer delete asserts only basedpyright needed, and the next
        # run without the skip failed on every one.
        consulted = (Path(sys.executable).parent / "basedpyright").is_file()
        with gate.argfile(files) as named:
            return context.run(
                [
                    sys.executable,
                    "-m",
                    fixer,
                    "--checker",
                    name.removesuffix("-check"),
                    "--fix",
                    "--threads",
                    str(count),
                    "--typechecker",
                    "pyrefly",
                    *(["basedpyright"] if consulted else []),
                    "--",
                    named,
                ],
            )
    # The checkers read no @argfile; they take Python files alone, ~360 KB of
    # paths at --all-files, well inside every ARG_MAX.
    tool, *flags = {
        "ty-check": ["ty", "check", "--force-exclude"],
        "pyrefly-check": ["pyrefly", "check", f"--threads={count}"],
        "basedpyright": ["basedpyright", f"--threads={count}"],
    }[name]
    return context.run([_tool(tool), *flags, *files])


class Flags(Protocol):
    """Parsed command-line flags."""

    handler: Callable[[Flags, gate.Context], int]
    command: str
    dependents: str | None
    fixer: str | None


def _parse_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> Flags:
    """Register one command per checker and parse ``argv``."""
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("ty-check", "pyrefly-check", "basedpyright"):
        checker = commands.add_parser(name, help=f"Run {name} over its spool.")
        checker.set_defaults(handler=_check, fixer=None)
        gate.add_dependents(checker)
        if name != "ty-check":
            checker.add_argument(
                "--fixer",
                metavar="MODULE",
                help="Run the checker through this module, which drops needless asserts.",
            )
    return cast(Flags, parser.parse_args(argv))


def _check(flags: Flags, context: gate.Context) -> int:
    return typecheck(
        flags.command,
        context=context,
        dependents=flags.dependents,
        fixer=flags.fixer,
    )


def _typechecked(
    context: gate.Context,
    *,
    files: Sequence[str],
    dependents: str | None,
    workers: int,
    depth: int,
) -> list[str]:
    """Return the checker's resolved scope, minus project excludes."""
    own = (
        list(files)
        if depth < 0
        else sorted(
            {
                p.as_posix()
                for f in files
                for p in sidecars.related(f, root=context.root)
            },
        )
    )
    widened = gate.walk(
        context,
        files=files,
        dependents=dependents,
        hops=depth,
        emit="files",
        workers=workers,
    )
    return scope.kept([*own, *widened], excludes=scope.excludes(context.root))


def _tool(name: str) -> str:
    """Return ``name``'s executable beside this interpreter, else from PATH."""
    beside = Path(sys.executable).parent / name
    return str(beside) if beside.is_file() else (shutil.which(name) or name)
