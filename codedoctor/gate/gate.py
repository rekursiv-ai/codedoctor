"""Collect a hook's files, or run a tool once over them at this machine's size.

A heavy hook is two entries in ``.pre-commit-config.yaml``: ``spool GATE`` takes
pre-commit's file chunks, then the gate runs once over all of them, sized to
this machine and below interactive priority. The spool hook's ``alias`` is the
gate's id, so ``pre-commit run GATE`` selects both; a gate whose spool was never
written fails rather than check nothing. The type checkers and the pytest gates
are their own commands; these are the generic ones.

A module a gate runs gets the files as one ``@argfile``, never on its command
line: ``--all-files`` is ~1 MB of paths, past macOS's 1 MiB ``ARG_MAX``. Its
parser takes ``fromfile_prefix_chars="@"``.

Commands:
  spool GATE     Add pre-commit's files to GATE's spool.
  run GATE       A module once over GATE's files: ``-m MODULE ... --workers N
                 -- @FILES``.
  threaded NAME  A command, each ``{workers}`` in it set to the count.

Examples:
  python -m codedoctor.gate spool leaks a.py b.py
  python -m codedoctor.gate run --when OPT_IN leaks -- pkg.leaks --strict
  python -m codedoctor.gate threaded pyrefly -- pyrefly check --threads={workers}

"""

from __future__ import annotations

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import util
from pathlib import Path
from typing import Protocol, cast

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

from codedoctor.gate import spool
from codedoctor.lib.worker_count import default_workers, worker_count


def main() -> int:
    """Spool files, or run a module or command over them.

    Returns:
      exit_code: 0 when the gate passed.

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    flags = _parse_args(parser)
    return flags.handler(flags, context())


@dataclass(frozen=True, slots=True, kw_only=True)
class Context:
    """What a gate reads and runs.

    Attributes:
      directory: The spool directory.
      key: The pre-commit run.
      root: The project root, holding ``pyproject.toml``; the tools' cwd.
      environ: Environment the overrides are read from.
      run: Runs one argv; returns its exit code, 127 when it is not installed.
      output: Runs one argv; returns its stdout, or None when it failed.
      installed: Whether a module can be imported.
      which: Finds an executable on PATH.

    """

    directory: Path
    key: int
    root: Path
    environ: Mapping[str, str]
    run: Callable[[Sequence[str]], int]
    output: Callable[[Sequence[str]], str | None]
    installed: Callable[[str], bool]
    which: Callable[[str], str | None]


def context() -> Context:
    """Return this process's context, after dropping below interactive priority.

    Every gate's ``main`` starts here, so each one runs at ``nice 19``.

    Returns:
      context: The spool, root, and tool runners of this pre-commit run.

    """
    os.nice(19)
    return Context(
        directory=Path(tempfile.gettempdir()) / f"precommit-spool-{os.getuid()}",
        key=spool.run_key(os.getpid(), process=_process),
        root=Path.cwd(),
        environ=os.environ,
        run=run_argv,
        output=output_argv,
        installed=_installed,
        which=shutil.which,
    )


def run(
    name: str,
    *,
    context: Context,
    when: str | None,
    command: Sequence[str],
) -> int:
    """Run ``python -m COMMAND --workers N -- FILES`` once over spool ``name``.

    Args:
      name: The gate, which names its spool and its ``WORKERS_<NAME>`` override.
      context: What the gate reads and runs.
      when: Variable that must hold a positive integer for the gate to run;
        None always runs.
      command: The module and its leading arguments.

    Returns:
      exit_code: The module's; 0 when skipped or nothing was spooled; 1 when
        the spool was never written.

    """
    files = drained(name, context=context)
    if when is not None and not positive(context.environ.get(when)):
        return 0
    if files is None:
        return unspooled(name)
    if not files:
        return 0
    count = workers(name, environ=context.environ)
    with argfile(files) as named:
        return context.run(
            [sys.executable, "-m", *command, "--workers", str(count), "--", named],
        )


@contextmanager
def argfile(args: Sequence[str]) -> Generator[str]:
    """Yield ``@PATH``, a file holding ``args`` one per line, removed afterwards.

    Args:
      args: The arguments, as argparse's and pytest's ``@`` prefix reads them.

    Yields:
      argument: ``@PATH``, which the tool expands back into ``args``.

    """
    with tempfile.TemporaryDirectory(
        prefix="gate-",  # pragma: no mutate -- any name serves.
    ) as temp:
        path = Path(temp) / "args"
        path.write_text("".join(f"{arg}\n" for arg in args))
        yield f"@{path}"


def drained(name: str, *, context: Context) -> list[str] | None:
    """Return spool ``name``'s paths for this run that still exist, removing the spool.

    A file spooled and then deleted before its gate ran -- another process's
    probe, in a shared worktree -- made ty report an I/O error and the pyrefly
    fixer raise; no gate can check a file that is gone.

    Args:
      name: The spool.
      context: What the gate reads; paths are relative to its root.

    Returns:
      paths: The surviving paths, in order; None when nothing was ever spooled.

    """
    spooled = spool.drain(context.directory, gate=name, key=context.key)
    if spooled is None:
        return None
    return [path for path in spooled if (context.root / path).exists()]


def threaded(name: str, *, context: Context, command: Sequence[str]) -> int:
    """Run ``command`` with each ``{workers}`` set to gate ``name``'s count.

    Args:
      name: The gate; also names the ``WORKERS_<NAME>`` override.
      context: What the gate reads and runs.
      command: The argv; pre-commit appends any file names after it.

    Returns:
      exit_code: The command's.

    """
    count = str(workers(name, environ=context.environ))
    return context.run([part.replace("{workers}", count) for part in command])


def workers(name: str, *, environ: Mapping[str, str]) -> int:
    """Return gate ``name``'s worker count.

    ``WORKERS_<NAME>`` wins, then whatever ``default_workers`` reads. Per gate
    because CI's runners fit fewer workers for some gates than others.

    Args:
      name: The gate.
      environ: Environment the overrides are read from.

    Returns:
      workers: At least 1.

    """
    override = f"WORKERS_{name.replace('-', '_').upper()}"
    if flagged(environ, override):
        return worker_count(environ[override])
    return default_workers(environ=environ)


def scope(name: str, *, environ: Mapping[str, str]) -> int:
    """Resolve a hook's scope: exact is -1, sidecar is 0, affected is positive.

    A non-granular ``PRECOMMIT_SCOPE`` overrides every individual setting.
    Otherwise ``PRECOMMIT_SCOPE_<HOOK_ID>`` overrides the hook's default.

    Args:
      name: Hook ID, with hyphens normalized to underscores in its variable.
      environ: Environment holding the scope overrides.

    Returns:
      depth: -1 for exact, 0 for sidecar, or the positive dependency depth.

    Raises:
      ValueError: A selected setting is not exact, sidecar, or affected:N.

    """
    variable = "PRECOMMIT_SCOPE"
    value = environ.get(variable, "granular")
    if value == "granular":
        variable = f"PRECOMMIT_SCOPE_{name.replace('-', '_').upper()}"
        default = (
            "affected:3"
            if name in {"ty-check", "pyrefly-check", "basedpyright"}
            else "sidecar"
            if name in {"pytest", "mutation"}
            else "exact"
        )
        value = environ.get(variable, default)
    if value == "exact":
        return -1
    if value == "sidecar":
        return 0
    if value.startswith("affected:") and (depth := positive(value[9:])):
        return depth
    raise ValueError(
        f"{variable}: invalid scope {value!r}; use exact, sidecar, affected:N",
    )


def positive(value: str | None) -> int:
    """Return ``value`` as a positive integer, or 0 for anything else.

    An allowlist: only a positive integer without a leading zero counts. The
    opt-ins it reads cost minutes when they run by mistake, and ``0`` once read
    as on.

    Args:
      value: The variable's value; None when it is unset.

    Returns:
      count: The value, or 0.

    """
    if value is None or not re.fullmatch(r"[1-9][0-9]*", value):
        return 0
    return int(value)


# A hook cannot ask pre-commit whether a sibling ran, but `SKIP` reaches every hook's
# environment, so one token can tell its readers too: the index's readers stop
# reading, and `coverage-floor` stops waiting for the `pytest` run it rides.
def skipped(environ: Mapping[str, str], token: str) -> bool:
    """Return whether pre-commit's ``SKIP`` in ``environ`` names ``token``."""
    skip = environ.get("SKIP")
    return skip is not None and token in {name.strip() for name in skip.split(",")}


def flagged(environ: Mapping[str, str], name: str) -> bool:
    """Return whether variable ``name`` is set to anything but the empty string.

    Any non-empty value is on, ``0`` included; unset and empty are off. A
    switch that must not turn on by mistake reads :func:`positive` instead.

    Args:
      environ: The environment.
      name: The variable.

    Returns:
      on: Whether it holds a non-empty value.

    """
    return environ.get(name, "") != ""


def run_argv(argv: Sequence[str]) -> int:
    """Run ``argv``; return its exit code, or 127 and a message when not installed.

    Args:
      argv: The command.

    Returns:
      exit_code: The command's, or 127.

    """
    try:
        return subprocess.run(  # noqa: S603 -- gate argv.
            argv,
            check=False,  # pragma: no mutate[truthiness] -- Subprocess reads check only as a truth value.
        ).returncode
    except FileNotFoundError:
        return _missing(argv[0])


def unspooled(name: str) -> int:
    """Report a gate run without its spool hook; return the failing status."""
    sys.stderr.write(
        f"{name}: nothing was spooled. Its `{name}-spool` hook collects the "
        f"files, and `pre-commit run {name}` selects both.\n",
    )
    return 1


def walk(
    context: Context,
    *,
    files: Sequence[str],
    dependents: str | None,
    hops: int,
    emit: str,
    workers: int,
) -> list[str]:
    """Return what ``dependents`` names ``hops`` from ``files``; [] when off or failed.

    Args:
      context: What the gate reads and runs.
      files: The spooled files.
      dependents: Module whose CLI walks the reverse dependencies; None is off.
      hops: How far to walk; 0 is off.
      emit: ``files`` or ``nodeids``.
      workers: Seeds walked at once.

    Returns:
      found: One path or nodeid per entry.

    Raises:
      RuntimeError: The walk failed while ``AFFECTED_REQUIRE_GRAPH`` is set.

    """
    if not files or hops <= 0 or skipped(context.environ, "harvest-affected"):
        return []
    if dependents is None:
        sys.stderr.write("scope: dependency graph unavailable; using sidecars\n")
        return []
    with argfile(files) as named:
        found = context.output(
            [
                sys.executable,
                "-m",
                dependents,
                "--emit",
                emit,
                "--depth",
                str(hops),
                "--workers",
                str(workers),
                "--",
                named,
            ],
        )
    if found is None and flagged(context.environ, "AFFECTED_REQUIRE_GRAPH"):
        raise RuntimeError(
            f"{dependents} failed; AFFECTED_REQUIRE_GRAPH forbids the sidecar fallback.",
        )
    if not (lines := list[str]() if found is None else found.splitlines()):
        sys.stderr.write(
            "scope: dependency graph returned no selection; using sidecars\n",
        )
    return lines


def add_dependents(parser: argparse.ArgumentParser) -> None:
    """Register ``--dependents``, the module that widens a gate's files."""
    parser.add_argument(
        "--dependents",
        metavar="MODULE",
        help="Widen to dependents with this module's CLI when opted in.",
    )


class Flags(Protocol):
    """Parsed command-line flags."""

    handler: Callable[[Flags, Context], int]
    command: str
    gate: str
    paths: list[str]
    when: str | None
    argv: list[str]


def output_argv(argv: Sequence[str]) -> str | None:
    """Run ``argv``; return its stdout, or None when it failed or is not installed.

    Stderr is the tool's diagnostics and reaches the hook's own: capturing it
    hid why a widened gate fell back to its floor.

    Args:
      argv: The command.

    Returns:
      stdout: The command's output on exit 0; None otherwise.

    """
    try:
        done = subprocess.run(  # noqa: S603 -- gate argv.
            argv,
            stdout=subprocess.PIPE,
            text=True,
            check=False,  # pragma: no mutate[truthiness] -- Subprocess reads check only as a truth value.
        )
    except FileNotFoundError:
        _missing(argv[0])
        return None
    return done.stdout if done.returncode == 0 else None


def _missing(tool: str) -> int:
    """Report a tool that is not installed; return the shell's status for it."""
    sys.stderr.write(f"{tool}: command not found\n")
    return 127


def _installed(module: str) -> bool:
    try:
        return util.find_spec(module) is not None
    except ModuleNotFoundError:
        return False


def _process(pid: int) -> tuple[int, str] | None:
    """Return ``pid``'s parent and command line, from ``ps``."""
    done = subprocess.run(  # noqa: S603 -- fixed command, numeric pid.
        [  # noqa: S607 -- system ps.
            "ps",
            "-o",
            "ppid=,command=",
            # Linux's quick mode avoids scanning every unrelated process.
            "-q" if sys.platform == "linux" else "-p",
            str(pid),
        ],
        capture_output=True,
        text=True,
        check=False,  # pragma: no mutate[truthiness] -- Subprocess reads check only as a truth value.
    )
    parent, _, command = done.stdout.strip().partition(" ")
    return (int(parent), command) if parent.isdigit() else None


def _parse_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
) -> Flags:
    """Register the commands and parse ``argv``; a command follows ``--``."""
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))
    # Argparse drops the ``--`` itself, so ``argv`` is the command alone.
    if flags.command in {"run", "threaded"} and not flags.argv:
        parser.error(f"{flags.command}: name the command after --")
    return flags


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register ``spool``, ``run`` and ``threaded``."""
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("spool", help="Add files to a gate's spool.")
    collect.set_defaults(handler=_spool_files)
    collect.add_argument("gate", help="The gate whose spool to add to.")
    collect.add_argument("paths", nargs="*", help="Files pre-commit passed.")
    once = commands.add_parser("run", help="Run a module once over a spool.")
    once.set_defaults(handler=_run_once)
    once.add_argument("gate", help="The gate, naming its spool and worker override.")
    once.add_argument(
        "--when",
        metavar="VARIABLE",
        help="Run only when this variable holds a positive integer.",
    )
    once.add_argument(
        "argv",
        nargs=argparse.REMAINDER,
        help="The module, then its leading arguments.",
    )
    sized = commands.add_parser("threaded", help="Run a command at the worker count.")
    sized.set_defaults(handler=_run_threaded)
    sized.add_argument("gate", help="The gate, naming its worker override.")
    sized.add_argument(
        "argv",
        nargs=argparse.REMAINDER,
        help="The command; {workers} becomes the worker count.",
    )


def _spool_files(flags: Flags, context: Context) -> int:
    spool.append(context.directory, gate=flags.gate, key=context.key, paths=flags.paths)
    return 0


def _run_once(flags: Flags, context: Context) -> int:
    return run(flags.gate, context=context, when=flags.when, command=flags.argv)


def _run_threaded(flags: Flags, context: Context) -> int:
    return threaded(flags.gate, context=context, command=flags.argv)
