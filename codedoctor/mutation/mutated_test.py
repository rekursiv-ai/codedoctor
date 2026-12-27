"""Test mutation selection, sampling, snapshot layout, and result reporting."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from multiprocessing.context import BaseContext, ForkContext
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Final, NoReturn, Protocol, Self, TypedDict, cast
from urllib import request

import argparse
import ast
import fnmatch
import hashlib
import importlib
import io
import json
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib

from mutmut import configuration
from mutmut.mutation.data import LineSpan, MutantLineSpans, SourceFileMutationData
from mutmut.mutation.file_mutation import (
    MutatedFile,
    create_mutations,
    mutate_file_contents,
)
from mutmut.mutation.trampoline_templates import CLASS_NAME_SEPARATOR
from mutmut.state import state
from mutmut.utils.format_utils import get_mutant_name
from treekle import from_plain, to_plain

import libcst as cst
import numpy as np
import pytest

from codedoctor.mutation import mutated, mutmut_adapter


if TYPE_CHECKING:
    from collections.abc import Iterator

from collections.abc import Mapping

from codedoctor.mutation.mutated import (
    Shard,
    ShardReport,
    _functions_in,
    _only_unobservable,
    copy_snapshot,
    fork_safe_env,
    function_filters,
    mutable_sources,
    mutant_outcomes,
    plan_shards,
    run_shard,
    sample,
    sample_size,
    single_threaded_env,
)


_CWD: Final[Path] = Path(__file__).resolve().parent


def _repo(tmp_path: Path, *, body: str) -> Path:
    """Return a git root holding ``pkg/mod.py`` with ``body``."""
    package = tmp_path / "pkg"
    package.mkdir(parents=True)
    (tmp_path / ".git").mkdir()
    _ = (package / "mod.py").write_text(body, encoding="utf-8")
    _ = (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["pkg"]\n',
        encoding="utf-8",
    )
    return tmp_path


def _runnable(root: Path, *, source_paths: str = '["pkg"]') -> None:
    """Configure ``root`` so mutmut can run its pytest suite in isolation."""
    (root / "pyproject.toml").write_text(
        f"[tool.mutmut]\nsource_paths = {source_paths}\n"
        "mutate_only_covered_lines = true\n"
        'pytest_add_cli_args = ["-o", "addopts="]\n'
        '[tool.pytest.ini_options]\npythonpath = ["."]\n',
    )
    (root / ".gitignore").write_text("runtime/\n")


def _git(root: Path, *args: str) -> None:
    """Run git in ``root``."""
    subprocess.run(["git", *args], cwd=root, check=True)  # noqa: S603, S607 -- git from PATH; arguments are test literals.


def _template(root: Path, tmp_path: Path) -> Path:
    """Lay out ``root`` whole as the template shards clone, without git."""
    template = tmp_path / "template"
    shutil.copytree(root, template, symlinks=True)
    return template


class _SnapshotMutmut(TypedDict):
    source_paths: list[str]
    pytest_add_cli_args_test_selection: list[str]


class _SnapshotTool(TypedDict):
    mutmut: _SnapshotMutmut


class _SnapshotProject(TypedDict):
    """The part of a snapshot's ``pyproject.toml`` that ``mutmut run`` reads."""

    tool: _SnapshotTool


@dataclass(frozen=True, slots=True, kw_only=True)
class _Mutmut:
    """Stand in for ``mutmut run`` in a snapshot: mutmut's own mutants, given verdicts.

    Each source the snapshot names is mutated by mutmut's library, under mutmut's
    names, as the CLI does; each mutant's exit code is then ``codes``'s for its
    function, 1 (killed) for any other. One real run stays in
    ``test_a_surviving_mutant_is_reported_with_its_diff``.

    Attributes:
      codes: Exit codes by mangled function name, such as ``x_second``.
      argvs: Each command the snapshot was handed, in order.
      tests: The tests each snapshot selected, in order.
      layouts: What each snapshot's tests run among, before mutation: every path
        under its ``mutants/``, a symlink as ``path -> target``.

    """

    codes: Mapping[str, int] = field(default_factory=dict[str, int])
    argvs: list[list[str]] = field(default_factory=list[list[str]])
    tests: list[list[str]] = field(default_factory=list[list[str]])
    layouts: list[set[str]] = field(default_factory=list[set[str]])

    def __call__(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: float | None,
    ) -> subprocess.CompletedProcess[str]:
        del env, timeout_sec
        self.argvs.append(argv)
        settings = from_plain(
            tomllib.loads((cwd / "pyproject.toml").read_text()),
            _SnapshotProject,
        )["tool"]["mutmut"]
        self.tests.append(settings["pytest_add_cli_args_test_selection"])
        tree = cwd / "mutants"
        self.layouts.append(
            {
                f"{path.relative_to(tree)} -> {path.readlink()}"
                if path.is_symlink()
                else str(path.relative_to(tree))
                for path in tree.rglob("*")
                if "__pycache__" not in path.parts
            },
        )
        for source in settings["source_paths"]:
            generated = mutate_file_contents(source, (cwd / source).read_text())
            path = cwd / "mutants" / source
            path.write_text(generated.code)
            data = SourceFileMutationData(path=path)
            data.exit_code_by_key = {
                get_mutant_name(Path(source), name): self.codes.get(
                    name.partition("__mutmut_")[0],
                    1,
                )
                for name in generated.mutant_names
            }
            data.save()
        return subprocess.CompletedProcess(argv, 0, "", "")


_TWO_FUNCTIONS = """\
def first(value):
    return value + 1


def second(value):
    return value * 2
"""


@pytest.fixture(autouse=True)
def isolate_mutation_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[Path]:
    """Keep the outer seed, git config, and project out, and snapshots inside.

    Mutmut's configuration is a process global read from the cwd, so each
    test starts in an empty project rather than wherever pytest was launched.

    Yields:
      temporary: Directory ``TemporaryDirectory`` snapshots are created in.

    """
    monkeypatch.delenv("PRECOMMIT_MUTATION_SEED", raising=False)
    monkeypatch.delenv("PRECOMMIT_SCOPE", raising=False)
    monkeypatch.delenv("PRECOMMIT_SCOPE_MUTATION", raising=False)
    monkeypatch.delenv("SKIP", raising=False)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    # The projects here need no installed plugin, and each mutmut phase's pytest
    # would import every one: a real run took 4.2 s with them, 2.8 s without.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    temporary = tmp_path_factory.mktemp("snapshots")
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    project = tmp_path_factory.mktemp("project")
    (project / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["."]\n')
    monkeypatch.chdir(project)
    configuration.reset_config()
    # Under mutmut's stats phase every trampoline hit reads this; loaded lazily,
    # it would come from whichever directory a test had moved into.
    configuration.config()
    yield temporary
    configuration.reset_config()


def test_every_function_in_a_named_file_is_selected(tmp_path: Path) -> None:
    """Files in, functions out: no diff decides which functions count."""
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == (
        "pkg.mod.x_first__mutmut_*",
        "pkg.mod.x_second__mutmut_*",
    )


def test_selection_restores_the_configuration_it_found(tmp_path: Path) -> None:
    """A mutmut session's stats phase keeps reading the configuration it loaded."""
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    before = configuration.config()

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",))
    assert configuration.config() is before


def test_parallel_selection_matches_serial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    files = ["pkg/mod.py", "pkg/mod.py"]
    (root / "pkg/a.py").write_text("def a():\n    return 1\n")
    files.append("pkg/a.py")
    sizes: list[int] = []

    def pool(*, max_workers: int, mp_context: ForkContext) -> ThreadPoolExecutor:
        sizes.append(max_workers)
        return _selection_thread_pool(max_workers=max_workers, mp_context=mp_context)

    monkeypatch.setattr(mutated, "ProcessPoolExecutor", pool)

    serial = function_filters(root, files=files, sources=("pkg",))
    assert sizes == []
    assert function_filters(root, files=files, sources=("pkg",), workers=2) == serial
    assert sizes == [2]
    assert serial == (
        "pkg.a.x_a__mutmut_*",
        "pkg.mod.x_first__mutmut_*",
        "pkg.mod.x_second__mutmut_*",
    )


def _selection_thread_pool(
    *,
    max_workers: int,
    mp_context: ForkContext,
) -> ThreadPoolExecutor:
    """Run concurrent selection; the fork-count test owns real process creation."""
    assert max_workers == 2
    assert mp_context.get_start_method() == "fork"
    return ThreadPoolExecutor(max_workers=max_workers)


def test_selection_never_runs_a_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)

    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(subprocess, "run", refuse)

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",))


def test_a_file_outside_source_paths_is_skipped(tmp_path: Path) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    _ = (root / "other.py").write_text(_TWO_FUNCTIONS, encoding="utf-8")

    assert function_filters(root, files=["other.py"], sources=("pkg",)) == ()


@pytest.mark.parametrize("name", ["mod_test.py", "test_mod.py", "conftest.py"])
def test_test_files_are_never_mutated(tmp_path: Path, name: str) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    _ = (root / "pkg" / name).write_text(_TWO_FUNCTIONS, encoding="utf-8")

    assert function_filters(root, files=[f"pkg/{name}"], sources=("pkg",)) == ()


def test_a_method_is_named_with_its_class(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        body="class Holder:\n    def method(self, value):\n        return value + 1\n",
    )

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == (
        "pkg.mod.xǁHolderǁmethod__mutmut_*",
    )


def test_the_class_separator_default_matches_mutmuts_own(tmp_path: Path) -> None:
    path = tmp_path / "mod.py"
    path.write_text("class Holder:\n    def method(self):\n        return 1\n")
    assert _functions_in(path) == (
        f"x{CLASS_NAME_SEPARATOR}Holder{CLASS_NAME_SEPARATOR}method",
    )


@pytest.mark.parametrize("identifier", ["K", "ｆ", "e\u0301", "fǁ"])
@pytest.mark.parametrize(
    "declaration",
    [
        "def {identifier}():\n    return 1\n",
        "class {identifier}:\n    def method(self):\n        return 1\n",
        "class Holder:\n    def {identifier}(self):\n        return 1\n",
    ],
)
def test_unsupported_identifiers_report_the_source(
    tmp_path: Path,
    identifier: str,
    declaration: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_bytes(
        (
            declaration.format(identifier=identifier)
            + "def ordinary():\n    return 2\n"
        ).encode(),
    )

    with pytest.raises(ValueError, match=re.escape(str(path))) as raised:
        _functions_in(path)
    assert str(raised.value).startswith(f"{path}: mutmut does not support identifier ")
    assert identifier in str(raised.value)


@pytest.mark.parametrize(
    ("patterns", "expected"),
    [("[]", ("pkg.mod.x_first__mutmut_*",)), ('["return"]', ())],
)
def test_mutation_patterns_come_from_the_supplied_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    patterns: str,
    expected: tuple[str, ...],
) -> None:
    root = tmp_path / "root"
    package = root / "pkg"
    package.mkdir(parents=True)
    (package / "mod.py").write_text("def first():\n    return 1\n")
    (root / "pyproject.toml").write_text(
        f'[tool.mutmut]\nsource_paths = ["pkg"]\ndo_not_mutate_patterns = {patterns}\n',
    )
    child = root / "other"
    child.mkdir()
    (child / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["."]\ndo_not_mutate_patterns = ["return"]\n',
    )
    monkeypatch.chdir(child)
    configuration.reset_config()
    try:
        configuration.config()
        assert (
            function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == expected
        )
        assert Path.cwd() == child
        assert configuration.config().do_not_mutate_patterns == ["return"]
    finally:
        configuration.reset_config()


@pytest.mark.parametrize(
    "setting",
    ['do_not_mutate = ["blocked.py"]', 'only_mutate = ["allowed.py"]'],
)
def test_file_exclusions_do_not_consume_the_function_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setting: str,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        f'[tool.mutmut]\nsource_paths = ["."]\n{setting}\n',
    )
    for name in ("blocked.py", "allowed.py"):
        (tmp_path / name).write_text("def first():\n    return 1\n")
    monkeypatch.chdir(tmp_path)
    configuration.reset_config()
    try:
        assert function_filters(
            tmp_path,
            files=["blocked.py", "allowed.py"],
            sources=(".",),
        ) == ("allowed.x_first__mutmut_*",)
    finally:
        configuration.reset_config()


def test_a_nested_function_selects_its_enclosing_method(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        body=(
            "class Holder:\n"
            "    def method(self, value):\n"
            "        def helper(inner):\n"
            "            return inner + 1\n"
            "        return helper(value)\n"
        ),
    )

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == (
        "pkg.mod.xǁHolderǁmethod__mutmut_*",
    )


def test_a_nested_classes_method_selects_nothing(tmp_path: Path) -> None:
    root = _repo(
        tmp_path,
        body=(
            "class Outer:\n"
            "    class Inner:\n"
            "        def deep(self, value):\n"
            "            return value + 1\n"
        ),
    )

    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == ()


@pytest.mark.parametrize("source", ["pkg", "pkg/", "./pkg"])
def test_source_path_spellings_select_the_same_function(
    tmp_path: Path,
    source: str,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg/fresh.py").write_text(_TWO_FUNCTIONS)
    assert function_filters(root, files=["./pkg/fresh.py"], sources=(source,)) == (
        "pkg.fresh.x_first__mutmut_*",
        "pkg.fresh.x_second__mutmut_*",
    )


@pytest.mark.parametrize("decorator", ["classmethod", "staticmethod"])
def test_a_class_or_static_method_is_selected(tmp_path: Path, decorator: str) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        f"class Holder:\n    @{decorator}\n    def first(cls):\n        return 1\n",
    )
    assert _functions_in(path) == ("xǁHolderǁfirst",)


def test_function_filter_excludes_a_longer_function_name(tmp_path: Path) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg/fresh.py").write_text("def foo():\n    return 1\n")
    filters = function_filters(root, files=["pkg/fresh.py"], sources=("pkg",))
    assert any(fnmatch.fnmatch("pkg.fresh.x_foo__mutmut_1", p) for p in filters)
    assert not any(fnmatch.fnmatch("pkg.fresh.x_foobar__mutmut_1", p) for p in filters)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_utf8_names_are_selected_with_every_source_newline(
    tmp_path: Path,
    newline: str,
) -> None:
    path = tmp_path / "mod.py"
    source = (
        "def café():\n    return 1\n\n"
        "class Holder:\n    def méthod(self):\n        return 2\n"
    )
    path.write_bytes(source.replace("\n", newline).encode())

    assert _functions_in(path) == ("x_café", "xǁHolderǁméthod")


def test_invalid_mutation_directives_name_the_source_file(tmp_path: Path) -> None:
    path = tmp_path / "mod.py"
    path.write_text("# pragma: no mutate end\ndef first():\n    return 1\n")

    with pytest.raises(ValueError, match=re.escape(str(path))):
        _functions_in(path)


@pytest.mark.parametrize("prefix", ["def first(value):", "async def first(value):"])
@pytest.mark.parametrize("docstring", ["", '    """Contract."""\n'])
@pytest.mark.parametrize("body", ["...", "pass", "return value", "return ..."])
def test_declarations_do_not_consume_the_function_budget(
    tmp_path: Path,
    prefix: str,
    docstring: str,
    body: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        f"{prefix}\n{docstring}    {body}\n\n"
        "class Contract:\n    def method(self):\n        ...\n\n"
        "def implemented():\n    return 1\n",
    )

    assert _functions_in(path) == ("x_implemented",)


@pytest.mark.parametrize("body", ["...", "pass", '"""Contract."""\n        ...'])
def test_a_stub_with_mutable_defaults_is_not_selected(
    tmp_path: Path,
    body: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        "class Contract:\n"
        f"    def stub(self, flag=False, prefix=''):\n        {body}\n\n"
        "    def real(self, flag=False):\n        return flag\n",
    )

    assert _functions_in(path) == ("xǁContractǁreal",)


@pytest.mark.parametrize(
    "annotation",
    ["language.tensor", "'tuple[language.tensor, ...]'", "language.tuple"],
)
def test_triton_kernel_bodies_are_not_selected(tmp_path: Path, annotation: str) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        f"def _body(ptr: {annotation}, n: int):\n    return ptr + n\n\n"
        "def build(language_tensor: int):\n    return language_tensor + 1\n",
    )

    assert _functions_in(path) == ("x_build",)


@pytest.mark.parametrize("body", ["...\n    return 1", "return ..."])
def test_executable_bodies_containing_ellipsis_are_selected(
    tmp_path: Path,
    body: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text(f'def implemented(value=1):\n    """Contract."""\n    {body}\n')

    assert _functions_in(path) == ("x_implemented",)


@pytest.mark.parametrize("decoration", ["@cache", "@property", "@other\n@classmethod"])
def test_unsupported_decorators_do_not_consume_the_function_budget(
    tmp_path: Path,
    decoration: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        f"{decoration}\ndef first(value):\n    return value + 1\n\n"
        "def second(value):\n    return value * 2\n",
    )
    assert _functions_in(path) == ("x_second",)


@pytest.mark.parametrize("name", ["__new__", "__setattr__", "__getattribute__"])
def test_unsupported_special_methods_are_not_selected(
    tmp_path: Path,
    name: str,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text(
        f"class Holder:\n    def {name}(self, value):\n        return value + 1\n",
    )
    assert _functions_in(path) == ()


def test_a_file_that_does_not_parse_selects_nothing(tmp_path: Path) -> None:
    path = tmp_path / "mod.py"
    path.write_text("def broken(:\n")

    assert _functions_in(path) == ()


def test_a_directory_without_a_config_has_no_mutable_sources(tmp_path: Path) -> None:
    assert mutable_sources(tmp_path) == ()


@pytest.mark.parametrize("config", ['[project]\nname = "example"\n', "[tool]\n"])
def test_missing_mutmut_tables_select_no_sources(tmp_path: Path, config: str) -> None:
    (tmp_path / "pyproject.toml").write_text(config)

    assert mutable_sources(tmp_path) == ()


@pytest.mark.parametrize(
    "config",
    [
        "tool = 3\n",
        "[tool]\nmutmut = 3\n",
        '[tool.mutmut]\nsource_paths = "pkg"\n',
        '[tool.mutmut]\nsource_paths = ["pkg", 1, "lib"]\n',
    ],
)
def test_a_malformed_mutmut_table_is_an_error(tmp_path: Path, config: str) -> None:
    """A wrong shape is the author's typo, never silently fewer sources."""
    (tmp_path / "pyproject.toml").write_text(config)

    with pytest.raises(TypeError):
        mutable_sources(tmp_path)


def test_a_non_string_source_path_names_the_table(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["pkg", 1]\n',
    )

    with pytest.raises(TypeError) as raised:
        mutable_sources(tmp_path)
    assert str(raised.value) == (
        "[tool.mutmut] source_paths must be strings: ['pkg', 1]"
    )


class TestSample:
    """Sample functions evenly and stably."""

    filters: Final = tuple(
        f"{module}.x_{function}__mutmut_*"
        for module in ("a", "b", "c", "d", "e")
        for function in ("f", "g", "h", "i")
    )

    def test_every_function_can_be_sampled_whatever_its_module(self) -> None:
        """Taking the alphabetically first names would only ever pick module a."""
        picked = {
            name
            for seed in range(100)
            for name in sample(self.filters, seed=str(seed), size=4)
        }

        assert picked == set(self.filters)

    def test_a_seed_always_picks_the_same_functions(self) -> None:
        picks = sample(self.filters, seed="510", size=4)

        assert len(picks) == 4
        assert picks == tuple(sorted(picks))
        assert sample(tuple(reversed(self.filters)), seed="510", size=4) == picks

    def test_a_new_function_displaces_at_most_one_pick(self) -> None:
        """Redrawing with ``random.sample`` would replace most of the picks."""
        for seed in map(str, range(50)):
            before = set(sample(self.filters, seed=seed, size=4))
            after = set(sample((*self.filters, "z.x_new__mutmut_*"), seed=seed, size=4))

            assert len(before - after) <= 1

    def test_a_small_change_keeps_every_function(self) -> None:
        assert sample(self.filters[:3], seed="", size=4) == self.filters[:3]

    @pytest.mark.parametrize("size", [1, 7])
    def test_the_size_is_the_sample_size(self, size: int) -> None:
        assert len(sample(self.filters, seed="", size=size)) == size

    def test_a_larger_size_extends_a_smaller_ones_picks(self) -> None:
        """Bottom-k: raising the count adds functions; it never swaps them."""
        small = set(sample(self.filters, seed="510", size=2))

        assert small < set(sample(self.filters, seed="510", size=5))


@pytest.mark.parametrize(
    ("candidates", "rate", "most", "size"),
    [
        (30, 0.1, None, 3),
        (59, 0.05, None, 3),
        (459, 0.05, 4, 4),
        (459, 0.05, None, 23),
        (1, 0.05, 4, 1),
        (0, 0.05, 4, 0),
        (6, 1.0, None, 6),
        (6, 1.0, 2, 2),
    ],
)
def test_the_sample_size_is_the_rounded_up_rate_under_the_cap(
    candidates: int,
    rate: float,
    most: int | None,
    size: int,
) -> None:
    assert sample_size(candidates, rate=rate, most=most) == size


class TestMutantOutcomes:
    """Classify mutmut's recorded exit codes for the selected functions."""

    def test_killed_and_timed_out_mutants_need_no_attention(self) -> None:
        outcomes = mutant_outcomes(
            {"m.x_f__mutmut_1": 1, "m.x_f__mutmut_2": 36, "m.x_f__mutmut_3": 37},
            filters=("m.x_f__mutmut_*",),
        )

        assert not any(outcomes.values())

    def test_each_failure_mode_is_grouped(self) -> None:
        outcomes = mutant_outcomes(
            {
                "m.x_f__mutmut_1": 0,
                "m.x_f__mutmut_2": 33,
                "m.x_f__mutmut_3": None,
                "m.x_f__mutmut_4": -11,
            },
            filters=("m.x_f__mutmut_*",),
        )

        assert outcomes == {
            "survived": ("m.x_f__mutmut_1",),
            "no tests": ("m.x_f__mutmut_2",),
            "inconclusive": (
                "m.x_f__mutmut_3 (not checked, exit None)",
                "m.x_f__mutmut_4 (segfault, exit -11)",
            ),
            "unchecked": (),
        }

    def test_unselected_functions_sharing_a_prefix_are_ignored(self) -> None:
        outcomes = mutant_outcomes(
            {"m.x_f__mutmut_1": 1, "m.x_foo__mutmut_1": 0, "m.x_foo__mutmut_2": None},
            filters=("m.x_f__mutmut_*",),
        )

        assert not any(outcomes.values())

    def test_a_killed_mutant_does_not_hide_the_ones_after_it(self) -> None:
        outcomes = mutant_outcomes(
            {"m.x_f__mutmut_1": 1, "m.x_f__mutmut_2": 0},
            filters=("m.x_f__mutmut_*",),
        )

        assert outcomes["survived"] == ("m.x_f__mutmut_2",)

    def test_a_function_without_a_run_mutant_is_unchecked(self) -> None:
        outcomes = mutant_outcomes(
            {"m.x_f__mutmut_1": 1},
            filters=("m.x_f__mutmut_*", "m.x_g__mutmut_*"),
        )

        assert outcomes["unchecked"] == ("m.x_g__mutmut_*",)

    @pytest.mark.parametrize("suffix", ["1", "10", "100"])
    def test_exact_ids_do_not_select_longer_numeric_suffixes(self, suffix: str) -> None:
        name = f"m.x_f__mutmut_{suffix}"
        outcomes = mutant_outcomes(
            dict.fromkeys(
                ("m.x_f__mutmut_1", "m.x_f__mutmut_10", "m.x_f__mutmut_100"),
                0,
            ),
            filters=(name,),
        )

        assert outcomes == {
            "survived": (name,),
            "no tests": (),
            "inconclusive": (),
            "unchecked": (),
        }

    @pytest.mark.parametrize("code", [None, 1])
    def test_a_longer_checked_id_cannot_hide_a_missing_exact_id(
        self,
        code: int | None,
    ) -> None:
        outcomes = mutant_outcomes(
            {"m.x_f__mutmut_10": code},
            filters=("m.x_f__mutmut_1",),
        )

        assert outcomes == {
            "survived": (),
            "no tests": (),
            "inconclusive": (),
            "unchecked": ("m.x_f__mutmut_1",),
        }

    def test_empty_explicit_ids_select_nothing(self) -> None:
        outcomes = mutant_outcomes({"m.x_f__mutmut_1": 0}, filters=())

        assert not any(outcomes.values())


class _MutmutCli(Protocol):
    def tests_for_mutant_names(self, mutant_names: list[str], /) -> set[str]: ...


def test_selectors_run_clean_tests_for_only_the_exact_function(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> object:
        run_calls.append((args, kwargs))
        return subprocess.CompletedProcess([], 1, "", "")

    with monkeypatch.context() as patch:
        patch.setattr(mutated, "_run_mutmut", run)

        def copy_snapshot(*_args: object, **_kwargs: object) -> object:
            return None

        patch.setattr(mutated, "copy_snapshot", copy_snapshot)

        def paired_tests(*_args: object, **_kwargs: object) -> object:
            return ("t.py",)

        patch.setattr(mutated, "_paired_tests", paired_tests)
        run_shard(
            tmp_path,
            shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_foo__mutmut_*",)),
            snapshot=tmp_path / "snapshot",
            template=tmp_path,
            workers=1,
            timeout_sec=None,
        )
    argv = cast("list[str]", run_calls[-1][0][0])
    # Importing mutmut's CLI reads its config from the cwd, so it waits for the
    # fixture's project rather than running wherever pytest collects.
    cli = cast(_MutmutCli, importlib.import_module("mutmut.__main__"))
    # Restore before teardown: under mutmut this state is live, and its stats
    # hook writes to it when the test ends.
    with monkeypatch.context() as patch:
        patch.setattr(
            state(),
            "tests_by_mangled_function_name",
            {"pkg.mod.x_foo": {"test_foo"}, "pkg.mod.x_foobar": {"test_foobar"}},
        )
        tests = cli.tests_for_mutant_names(argv[argv.index("--max-children") + 2 :])

    assert tests == {"test_foo"}


@pytest.mark.cli_git
def test_the_template_holds_every_file_git_lists(tmp_path: Path) -> None:
    """Tests read tracked dotfiles and force-added files; ignored trees stay out."""
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    (root / ".gitignore").write_text("runtime/\n.venv/\n")
    (root / ".pre-commit-config.yaml").write_text("repos: []\n")
    (root / ".github/workflows").mkdir(parents=True)
    (root / ".github/workflows/ci.yml").write_text("on: push\n")
    (root / "runtime").mkdir()
    (root / "runtime/data").write_text("ignored")
    (root / "runtime/kept.py").write_text("force-added")
    (root / ".venv").mkdir()
    (root / ".venv/site.py").write_text("ignored")
    (root / "pkg/gone.py").write_text("deleted, still in the index")
    (root / "pkg/link.py").symlink_to("mod.py")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "add", "-f", "runtime/kept.py")
    (root / "pkg/gone.py").unlink()
    (root / "support.txt").write_text("untracked")
    template = tmp_path / "template"

    mutated.copy_template(root, template=template)

    assert {
        path.relative_to(template).as_posix()
        for path in template.rglob("*")
        if path.is_symlink() or path.is_file()
    } == {
        ".github/workflows/ci.yml",
        ".gitignore",
        ".pre-commit-config.yaml",
        "pkg/link.py",
        "pkg/mod.py",
        "pyproject.toml",
        "runtime/kept.py",
        "support.txt",
    }
    assert (template / "pkg/link.py").is_symlink()


def test_the_snapshot_mutates_sources_and_copies_the_rest_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    _runnable(root)
    (root / "support.txt").write_text("support")
    (root / "pkg/link.py").symlink_to("mod.py")
    template = _template(root, tmp_path)
    snapshot = tmp_path / "snapshot"
    argvs: list[list[str]] = []
    real = subprocess.run

    def run(argv: list[str], *, check: bool) -> subprocess.CompletedProcess[bytes]:
        argvs.append(argv)
        return real(argv, check=check)

    monkeypatch.setattr(subprocess, "run", run)

    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=("pkg/mod_test.py",),
        template=template,
    )

    (copy,) = argvs
    assert copy[0] == shutil.which("cp")
    assert (snapshot / "pkg/mod.py").is_file()
    assert not (snapshot / "mutants/pkg/mod.py").exists()
    assert (snapshot / "mutants/support.txt").read_text() == "support"
    assert (snapshot / "mutants/pkg/link.py").is_symlink()
    assert not (snapshot / "support.txt").exists()
    for config in (snapshot, snapshot / "mutants"):
        assert mutable_sources(config) == ("pkg/mod.py",)
    assert not (root / "mutants").exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_selected_source_symlinks_are_isolated_readable_files(
    tmp_path: Path,
    absolute: bool,
) -> None:
    root = tmp_path / "repo"
    package = root / "pkg"
    package.mkdir(parents=True)
    target = package / "mod.py"
    body = b"def first():\n    return 1\n"
    target.write_bytes(body)
    (package / "link.py").symlink_to(target if absolute else "mod.py")
    (root / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["pkg"]\n')
    snapshot = tmp_path / "snapshot"

    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/link.py",),
        tests=("pkg/link_test.py",),
        template=_template(root, tmp_path),
    )

    copied = snapshot / "pkg/link.py"
    assert copied.read_bytes() == body
    assert not copied.is_symlink()
    copied.write_bytes(b"isolated")
    assert target.read_bytes() == body


@pytest.mark.cli_git
def test_a_selected_symlink_runs_its_paired_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path, body="def first(value):\n    return value + 1\n")
    _runnable(root)
    _git(root, "init", "-q")
    (root / "pkg/link.py").symlink_to("mod.py")
    (root / "pkg/link_test.py").write_text(
        "from pkg.link import first\ndef test_first():\n    assert first(2) == 3\n",
    )
    run = _Mutmut()
    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/link.py"])

    assert mutated.main() == 0
    assert [argv[-2:] for argv in run.argvs] == [
        ["pkg.link.x_first__mutmut_*", "pkg.link.x_first__mutmut_1"],
    ]
    assert run.tests == [["pkg/link_test.py"]]
    assert not (root / "mutants").exists()


def test_emitting_filters_samples_without_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["."]\n')
    paths = ["other.py", "pkg/fresh.py", "script.py"]
    candidates_by_path = {
        "other.py": ("other.x_first__mutmut_*", "other.x_second__mutmut_*"),
        "pkg/fresh.py": ("pkg.fresh.x_first__mutmut_*", "pkg.fresh.x_second__mutmut_*"),
        "script.py": ("script.x_first__mutmut_*", "script.x_second__mutmut_*"),
    }
    for path in paths:
        (root / path).write_text(_TWO_FUNCTIONS)

    def file_filters(path: str, *, root: Path) -> tuple[str, ...]:
        del root
        return candidates_by_path[path]

    monkeypatch.setattr(mutated, "_file_filters", file_filters)
    monkeypatch.chdir(root)
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> NoReturn:
        run_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "run_shard", run)
    monkeypatch.setattr(
        sys,
        "argv",
        # One worker: the sample is what is measured, and forking cost 1s of it.
        [
            "mutated",
            "--emit",
            "filters",
            "--max-functions-sampled",
            "4",
            "--workers",
            "1",
            *paths,
        ],
    )

    assert mutated.main() == 0

    output = capsys.readouterr()
    candidates = function_filters(root, files=paths, sources=(".",))
    assert tuple(output.out.splitlines()) == sample(candidates, seed="", size=4)
    assert "4 selected; 2 skipped" in output.err
    assert run_calls == []
    assert not (root / "mutants").exists()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mutated",
            "--emit",
            "filters",
            "--function-sample-rate",
            "0.1",
            "--workers",
            "1",
            *paths,
        ],
    )

    assert mutated.main() == 0
    output = capsys.readouterr()
    assert len(output.out.splitlines()) == 1
    assert "[mutated] 1 selected; 5 skipped (seed '')\n" in output.err

    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--emit", "filters", "--seed", "7", "--workers", "1", *paths],
    )

    assert mutated.main() == 0
    output = capsys.readouterr()
    assert len(output.out.splitlines()) == 6
    assert "skipped" not in output.err


def test_the_paths_come_from_the_gates_argfile(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--all-files`` as argv overflowed macOS's ``ARG_MAX``; the gate hands an @argfile."""
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "mutation.args").write_text("pkg/mod.py\n")
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--emit", "filters", "--", "@mutation.args"],
    )

    assert mutated.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "pkg.mod.x_first__mutmut_*",
        "pkg.mod.x_second__mutmut_*",
    ]


def test_the_root_is_the_directory_of_the_nearest_pyproject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Run from a subdirectory: paths are cwd-relative, filters project-relative."""
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    monkeypatch.chdir(root / "pkg")
    monkeypatch.setattr(sys, "argv", ["mutated", "--emit", "filters", "mod.py"])

    assert mutated.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "pkg.mod.x_first__mutmut_*",
        "pkg.mod.x_second__mutmut_*",
    ]


@pytest.mark.parametrize("argv", [[], ["."], ["pkg"], ["pkg/"]])
def test_a_directory_mutates_the_python_files_under_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg/mod_test.py").write_text("def test_f():\n    pass\n")
    (root / "pkg/notes.txt").write_text("def first(): ...\n")
    (root / ".gitignore").write_text("pkg/ignored.py\n")
    (root / "pkg/ignored.py").write_text(_TWO_FUNCTIONS)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "--emit", "filters", *argv])

    assert mutated.main() == 0
    assert capsys.readouterr().out.splitlines() == [
        "pkg.mod.x_first__mutmut_*",
        "pkg.mod.x_second__mutmut_*",
    ]


def test_an_empty_worker_count_is_serial(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    flags, _ = mutated._parse_args(argparse.ArgumentParser(), argv=["--workers", ""])

    assert flags.workers == 1


def test_a_file_outside_the_project_is_an_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    (tmp_path / "other.py").write_text("def f():\n    return 1\n")
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "--emit", "filters", "../other.py"])

    assert mutated.main() == 1
    assert "cannot select functions" in capsys.readouterr().err


def test_flag_defaults_come_from_the_pyproject_table(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    with (root / "pyproject.toml").open("a") as handle:
        handle.write(
            "[tool.mutated]\nfunction-sample-rate = 0.5\nmax-functions-sampled = 1\n"
            'seed = "fixed"\n',
        )
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "--emit", "filters", "pkg/mod.py"])

    assert mutated.main() == 0
    picked = capsys.readouterr().out.splitlines()
    assert picked == list(
        sample(
            ("pkg.mod.x_first__mutmut_*", "pkg.mod.x_second__mutmut_*"),
            seed="fixed",
            size=1,
        ),
    )


def test_there_is_no_diff_base_flag() -> None:
    parser = argparse.ArgumentParser()
    mutated._add_arguments(parser)

    with pytest.raises(SystemExit):
        parser.parse_args(["--base", "HEAD"])


def test_invalid_emit_is_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "--emit", "typo"])

    with pytest.raises(SystemExit) as error:
        mutated.main()

    assert error.value.code == 2
    output = capfd.readouterr()
    assert output.out == ""
    assert "invalid choice" in output.err
    assert not (root / "mutants").exists()


@pytest.mark.cli_git
@pytest.mark.cli_python_subprocess
def test_missing_paired_tests_fails_without_running_a_repository_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    _git(root, "init", "-q")
    (root / "pkg/fresh.py").write_text(_TWO_FUNCTIONS)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/fresh.py"])

    assert mutated.main() == 1
    captured = capsys.readouterr()
    assert "mutation: pkg/fresh.py: no paired tests found\n" in captured.err
    assert "these files recorded no results" in captured.out
    assert "  pkg/fresh.py\n" in captured.out
    assert not (root / "mutants").exists()


@pytest.mark.cli_git
@pytest.mark.cli_python_subprocess
def test_a_surviving_mutant_is_reported_with_its_diff(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    isolate_mutation_environment: Path,
) -> None:
    """Run real mutmut so a change to its result format fails here, not in CI.

    A flat project, its root a package, so the mutants are what its tests import
    and not the snapshot's originals; its asset is read beside the module.
    """
    root = tmp_path / "repo"
    root.mkdir()
    (root / ".git").mkdir()
    _runnable(root, source_paths='["."]')
    _git(root, "init", "-q")
    (root / "__init__.py").touch()
    (root / "mod.py").write_text(
        "from pathlib import Path\n"
        "ASSET = Path(__file__).with_name('support.txt').read_text()\n"
        "def first(value):\n    return value + int(ASSET)\n",
    )
    (root / "support.txt").write_text("0")
    # Asserting only the type lets every mutant of the return survive.
    (root / "mod_test.py").write_text(
        "from mod import first\n"
        "def test_first():\n    assert isinstance(first(2), int)\n",
    )
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "mod.py"])

    assert mutated.main() == 1

    out = capsys.readouterr().out
    assert "survived the selected tests" in out
    assert "  mod.x_first__mutmut_1\n" in out
    assert "# mod.x_first__mutmut_1: survived\n--- mod.py\n+++ mod.py\n" in out
    assert "-    return value + int(ASSET)" in out
    assert not (root / "mutants").exists()
    assert not any(isolate_mutation_environment.iterdir())


def test_every_selected_function_must_be_exercised(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    _runnable(root)
    (root / "pkg/__init__.py").touch()
    (root / "pkg/mod_test.py").write_text(
        "from pkg.mod import first\ndef test_first():\n    assert first(2) == 3\n",
    )
    # 33 is mutmut's exit code for a mutant no test reaches.
    monkeypatch.setattr(mutated, "_run_mutmut", _Mutmut(codes={"x_second": 33}))

    report = run_shard(
        root,
        shard=Shard(
            source="pkg/mod.py",
            filters=("pkg.mod.x_first__mutmut_*", "pkg.mod.x_second__mutmut_*"),
        ),
        snapshot=tmp_path / "snapshot",
        template=_template(root, tmp_path),
        workers=1,
        timeout_sec=None,
    )

    assert report.failure == ""
    assert report.outcomes["unchecked"] == ()
    assert report.outcomes["no tests"]
    assert all(
        name.startswith("pkg.mod.x_second__mutmut_")
        for name in report.outcomes["no tests"]
    )
    assert not any(
        name.startswith("pkg.mod.x_first__mutmut_")
        for names in report.outcomes.values()
        for name in names
    )

    mutated._progress(report, done=1, total=1)
    summary = capsys.readouterr().err
    assert "no tests" in summary
    assert "unchecked" not in summary


@pytest.mark.cli_git
def test_a_function_whose_mutants_are_all_killed_passes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(
        tmp_path / "repo",
        body="def foo(value):\n    return value + 1\n\n"
        "def foobar(value):\n    return value + 2\n",
    )
    _runnable(root)
    (root / "pkg/__init__.py").touch()
    (root / "pkg/mod_test.py").write_text(
        "from pkg.mod import foo\ndef test_foo():\n    assert foo(2) == 3\n",
    )

    run = _Mutmut()
    monkeypatch.setattr(mutated, "_run_mutmut", run)

    report = run_shard(
        root,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_foo__mutmut_*",)),
        snapshot=tmp_path / "snapshot",
        template=_template(root, tmp_path),
        workers=1,
        timeout_sec=None,
    )

    assert report == ShardReport(
        source="pkg/mod.py",
        outcomes=dict.fromkeys(
            ("no tests", "inconclusive", "survived", "unchecked"),
            (),
        ),
        checked=report.checked,
    )
    assert report.checked > 0
    # ``foobar`` shares ``foo``'s prefix and is left unmutated, its own name aside.
    assert run.argvs[0][-2:] == ["pkg.mod.x_foo__mutmut_*", "pkg.mod.x_foo__mutmut_1"]
    assert not (tmp_path / "snapshot").exists()


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("x = cast(Foo.Bar, y)", "x = cast(None, y)", True),
        (
            "x = cast(\n    Foo,\n    load(y),\n)",
            "x = cast(\n    None,\n    load(y),\n)",
            True,
        ),
        ("x = typing.cast(Foo, y)", "x = typing.cast(None, y)", True),
        ("x = cast(Foo, y)", "x = cast(Foo, y)", False),
        ("x = cast(dict[str, int], y)", "x = cast(None, y)", True),
        ('x = cast("list[int]", y)', "x = cast(None, y)", True),
        ("x = cast(Foo, y)", "x = cast(Foo, None)", False),
        ("x = cast(Foo, y) + 1", "x = cast(Foo, y) - 1", False),
        ("x = f(Foo, y)", "x = f(None, y)", False),
        (
            'p.add("--n", type=int, help="Rows.")',
            'p.add("--n", type=int, help="XXRows.XX")',
            True,
        ),
        ("p.add('--n', help='Rows.')", "p.add('--n', help=None)", True),
        ("p.add('--n', help='Rows.')", "p.add('--n', help=SUPPRESS)", False),
        (
            'p.add("--n", default=8, help="Rows.")',
            'p.add("--n", default=9, help="Rows.")',
            False,
        ),
        ('p.add("--n", help="a" "b")', 'p.add("--n", help="a" "XXbXX")', True),
        ('p.add("--n", help="Rows.")', 'p.add("--N", help="Rows.")', False),
        # ``usedforsecurity`` only marks a digest's purpose; the digest is the same.
        (
            "h = hashlib.sha1(b, usedforsecurity=False)",
            "h = hashlib.sha1(b, usedforsecurity=True)",
            True,
        ),
        ("h = hashlib.sha1(b, usedforsecurity=False)", "h = hashlib.sha1(b, )", True),
        (
            "h = hashlib.sha1(b, usedforsecurity=False)",
            "h = hashlib.sha1(None, usedforsecurity=False)",
            False,
        ),
        # HTTP header names and codec names are looked up whatever their case.
        (
            'n = self.headers.get("Content-Length")',
            'n = self.headers.get("content-length")',
            True,
        ),
        # A bare ``headers`` may be a plain dict, whose keys are case-sensitive.
        (
            'n = headers.get("Content-Length")',
            'n = headers.get("CONTENT-LENGTH")',
            False,
        ),
        ('n = headers["Content-Length"]', 'n = headers["CONTENT-LENGTH"]', False),
        ('ok = r.headers.get("A") == "B"', 'ok = r.headers.get("A") == "b"', False),
        # Only the stdlib's text and codec calls look an encoding up by name.
        ('h = s.encode(encoding="utf-8")', 'h = s.encode(encoding="UTF-8")', True),
        ('h = f(x, encoding="utf-8")', 'h = f(x, encoding="UTF-8")', False),
        ('n = r.headers["Content-Length"]', 'n = r.headers["CONTENT-LENGTH"]', True),
        (
            'n = self.headers.get("Content-Length")',
            'n = self.headers.get("XXContent-LengthXX")',
            False,
        ),
        ('n = d.get("Content-Length")', 'n = d.get("content-length")', False),
        (
            'h = p.open("a", encoding="utf-8")',
            'h = p.open("a", encoding="UTF-8")',
            True,
        ),
        (
            'h = p.open("a", encoding="utf-8")',
            'h = p.open("a", encoding="XXutf-8XX")',
            False,
        ),
        # These flags are read only for their truth, so ``None`` is ``False``.
        (
            "t = json.dumps(x, ensure_ascii=False)",
            "t = json.dumps(x, ensure_ascii=None)",
            True,
        ),
        (
            "t = json.dumps(x, ensure_ascii=False)",
            "t = json.dumps(x, ensure_ascii=True)",
            False,
        ),
        (
            "p = ArgumentParser(add_help=False)",
            "p = ArgumentParser(add_help=None)",
            True,
        ),
        ("t = f(x, flag=False)", "t = f(x, flag=None)", False),
        # ``zip``'s ``strict`` defaults to ``False`` and is read only for its truth.
        ("z = zip(a, b, strict=False)", "z = zip(a, b, strict=None)", True),
        ("z = zip(a, b, strict=False)", "z = zip(a, b, )", True),
        ("z = zip(a, b, strict=False)", "z = zip(a, b, strict=True)", False),
        ("z = f(a, b, strict=False)", "z = f(a, b, )", False),
        # A last ``case _`` that does what falling off the end does: the checker
        # demands it for exhaustiveness, and deleting it changes nothing.
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case _:\n            return None\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            return 2\n",
            True,
        ),
        (
            (
                "def f(rs):\n    for r in rs:\n        match r:\n            case 1:\n"
                "                g()\n            case _:\n                continue\n"
            ),
            (
                "def f(rs):\n    for r in rs:\n        match r:\n            case 1:\n"
                "                g()\n"
            ),
            True,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            g()\n"
                "        case _:\n            pass\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            g()\n",
            True,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case 2:\n            return 3\n        case _:\n            return None\n"
            ),
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case 2:\n            return 3\n"
            ),
            True,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case 3:\n            return None\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            return 2\n",
            True,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case _ if g():\n            return None\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            return 2\n",
            False,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return None\n"
                "        case _:\n            return 2\n"
            ),
            "def f(r):\n    match r:\n        case _:\n            return 2\n",
            False,
        ),
        # Followed by more code, ending the call or the iteration skips it.
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case _:\n            return None\n    g()\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            return 2\n    g()\n",
            False,
        ),
        (
            (
                "def f(rs):\n    for r in rs:\n        match r:\n            case 1:\n"
                "                g()\n            case _:\n                continue\n"
                "        h()\n"
            ),
            (
                "def f(rs):\n    for r in rs:\n        match r:\n            case 1:\n"
                "                g()\n        h()\n"
            ),
            False,
        ),
        (
            (
                "def f(r):\n    match r:\n        case 1:\n            return 2\n"
                "        case _:\n            return 3\n"
            ),
            "def f(r):\n    match r:\n        case 1:\n            return 2\n",
            False,
        ),
        # A falsy docstring raises IndexError with either fallback.
        (
            'd = (__doc__ or "").split("\\n", 2)[2]',
            'd = (__doc__ or "XXXX").split("\\n", 2)[2]',
            True,
        ),
        (
            'd = (__doc__ or "a\\nb\\nc").split("\\n", 2)[2]',
            'd = (__doc__ or "XXa\\nb\\ncXX").split("\\n", 2)[2]',
            False,
        ),
        (
            'd = (__doc__ or "").split("\\n", 2)[2]',
            'd = (__doc__ or "a\\nb\\nIndexError").split("\\n", 2)[2]',
            False,
        ),
        (
            'd = (__doc__ or "").split("\\n")[0]',
            'd = (__doc__ or "XXXX").split("\\n")[0]',
            False,
        ),
        ('d = __doc__ or ""', 'd = __doc__ or "XXXX"', False),
        (
            'd = (__doc__ or "").split("\\n", 2)[2]',
            'd = (__doc__ or "").rsplit("\\n", 2)[2]',
            False,
        ),
        (
            'd = (__doc__ or "").split("\\n", 2)[2]',
            'd = (__doc__ and "").split("\\n", 2)[2]',
            False,
        ),
        # An empty separator raises ValueError, which the gate must not hit.
        ('d = (x or "").split("")[2]', 'd = (x or "XXXX").split("")[2]', False),
        (
            'd = (x or "").split("\\n", maxsplit=2)[2]',
            'd = (x or "XXXX").split("\\n", maxsplit=2)[2]',
            False,
        ),
    ],
)
def test_only_unobservable_mutants_are_dropped(
    before: str,
    after: str,
    expected: bool,
) -> None:
    assert _only_unobservable(before, after) is expected


@pytest.mark.parametrize(
    ("query", "replacement", "context", "expected"),
    [
        (
            "SELECT 1 FROM programs LIMIT 1",
            "select 1 from programs limit 1",
            True,
            True,
        ),
        (
            "SELECT 1 FROM programs LIMIT 1",
            "SELECT 1 FROM PROGRAMS LIMIT 1",
            True,
            True,
        ),
        (
            "SELECT 1 FROM programs LIMIT 1",
            "SELECT 2 FROM programs LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs LIMIT 1",
            "SELECT 1 FROM channels LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs LIMIT 1",
            "SELECT 1 FROM programs LIMIT 2",
            True,
            False,
        ),
        (
            "SELECT 'a' FROM programs LIMIT 1",
            "SELECT 'A' FROM programs LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT title FROM programs LIMIT 1",
            "SELECT TITLE FROM programs LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs LIMIT 1",
            "select 1 from programs limit 1",
            False,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
            "select 1 from programs where stop_ts > ? limit 1",
            True,
            True,
        ),
        (
            "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
            "SELECT 1 FROM PROGRAMS WHERE STOP_TS > ? LIMIT 1",
            True,
            True,
        ),
        (
            "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
            "select 1 from programs where stop_ts > ? limit 1",
            False,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
            "SELECT 1 FROM programs WHERE stop_ts >= ? LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
            "SELECT 1 FROM programs WHERE start_ts > ? LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE title = 'News' LIMIT 1",
            "SELECT 1 FROM programs WHERE title = 'NEWS' LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE title = :name LIMIT 1",
            "SELECT 1 FROM PROGRAMS WHERE TITLE = :NAME LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE title = ? COLLATE custom LIMIT 1",
            "SELECT 1 FROM PROGRAMS WHERE TITLE = ? COLLATE CUSTOM LIMIT 1",
            True,
            False,
        ),
        (
            "SELECT 1 FROM programs WHERE custom(title) = ? LIMIT 1",
            "SELECT 1 FROM PROGRAMS WHERE CUSTOM(TITLE) = ? LIMIT 1",
            True,
            False,
        ),
        (
            'SELECT 1 FROM programs WHERE "stop_ts" > ? LIMIT 1',
            'SELECT 1 FROM PROGRAMS WHERE "STOP_TS" > ? LIMIT 1',
            True,
            False,
        ),
        (
            "SELECT title FROM programs WHERE stop_ts > ? LIMIT 1",
            "SELECT TITLE FROM PROGRAMS WHERE STOP_TS > ? LIMIT 1",
            True,
            False,
        ),
    ],
)
def test_sqlite_numeric_projection_case_mutants(
    query: str,
    replacement: str,
    context: bool,
    expected: bool,
) -> None:
    module = (
        "import sqlite3\ndef _get_conn() -> sqlite3.Connection:\n"
        "    return sqlite3.connect(':memory:')\n"
        if context
        else ""
    )
    before = f"def f():\n    conn = _get_conn()\n    return conn.execute({query!r}).fetchone()\n"
    after = before.replace(repr(query), repr(replacement))
    assert _only_unobservable(before, after, context=module) is expected
    assert _only_unobservable(after, before, context=module) is expected


@pytest.mark.parametrize(
    "query",
    [
        "SELECT 1 FROM programs WHERE stop_ts < ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts <= ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts > ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts >= ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts = ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts == ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts != ? LIMIT 1",
        "SELECT 1 FROM programs WHERE stop_ts <> ? LIMIT 1",
    ],
)
def test_sqlite_parameter_comparison_case_preserves_rows_and_column_names(
    query: str,
) -> None:
    context = "import sqlite3\ndef _get_conn() -> sqlite3.Connection:\n    pass\n"
    before = f"def f():\n    conn = _get_conn()\n    return conn.execute({query!r}, (20,)).fetchone()\n"
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute("CREATE TABLE programs (stop_ts INTEGER)")
        conn.executemany("INSERT INTO programs VALUES (?)", [(10,), (20,), (30,)])
        cursor = conn.execute(query, (20,))
        expected = cursor.fetchall(), cursor.description
        for replacement in (query.lower(), query.upper()):
            cursor = conn.execute(replacement, (20,))
            assert (cursor.fetchall(), cursor.description) == expected
            after = before.replace(repr(query), repr(replacement))
            assert _only_unobservable(before, after, context=context)
            assert _only_unobservable(after, before, context=context)
    finally:
        conn.close()


@pytest.mark.parametrize(
    ("context", "assignment"),
    [
        ("import unrelated", "conn = _get_conn()"),
        ("import sqlite3 as other", "conn = _get_conn()"),
        ("import sqlite3", "conn = _get_conn(); conn = other()"),
        ("import sqlite3", "holder.conn = _get_conn()"),
        ("import sqlite3", "conn, other = _get_conn()"),
    ],
)
def test_sqlite_query_case_requires_an_unrebound_connection(
    context: str,
    assignment: str,
) -> None:
    context += "\ndef _get_conn() -> sqlite3.Connection:\n    pass\n"
    before = (
        "def f():\n    ASSIGNMENT\n"
        "    return conn.execute('SELECT 1 FROM programs LIMIT 1')\n"
    ).replace("ASSIGNMENT", assignment)
    after = before.replace(
        "SELECT 1 FROM programs LIMIT 1",
        "select 1 from programs limit 1",
    )
    assert not _only_unobservable(before, after, context=context)


def test_sqlite_query_canonical_form_is_lowercase() -> None:
    context = "import sqlite3\ndef _get_conn() -> sqlite3.Connection:\n    pass\n"
    source = "conn = _get_conn()\nconn.execute('SELECT 1 FROM PROGRAMS LIMIT 1')\n"
    assert mutated._erase_unobservable(source, context=context) == ast.dump(
        ast.parse(
            source.replace(
                "SELECT 1 FROM PROGRAMS LIMIT 1",
                "select 1 from programs limit 1",
            ),
        ),
    )


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("if value:\n        use(value)", True),
        (
            "if fetch:\n        with suppress(Exception):\n            value = fetch()\n    if value:\n        use(value)",
            True,
        ),
        ("if value:\n        use(value)\n    else:\n        fallback()", True),
        ("return value", False),
        ("return bool(value)", False),
        ("if value is None:\n        use(value)", False),
        ("if not value:\n        use(value)", False),
        ("if value:\n        use(value)\n    else:\n        use(value)", False),
        ("alias = value\n    if alias:\n        use(alias)", False),
        ("value['key'] = 1", False),
        ("value += other", False),
        ("del value", False),
        ("if value:\n        value = fetch()\n        use(value)", False),
        ("def inner():\n        return value\n    return inner", False),
        ("if value:\n        callback = lambda: value\n        use(callback)", False),
        ("return locals()", False),
        ("return vars()", False),
        ("return eval('value')", False),
        ("exec('use(value)')", False),
        ("class Inner:\n        snapshot = locals()", False),
    ],
)
@pytest.mark.parametrize("declaration", ["value: dict", "value"])
def test_falsy_local_initializers_require_truth_guarded_reads(
    body: str,
    expected: bool,
    declaration: str,
) -> None:
    before = f"def f():\n    {declaration} = {{}}\n    " + body + "\n"
    after = before.replace(f"{declaration} = {{}}", f"{declaration} = None")
    assert _only_unobservable(before, after) is expected
    assert _only_unobservable(after, before) is expected


@pytest.mark.parametrize("initializer", ["{}", "None", "1", "False", "'text'"])
@pytest.mark.parametrize("declaration", ["value", "value: dict"])
def test_falsy_local_canonical_ast(initializer: str, declaration: str) -> None:
    source = f"def f():\n    {declaration} = {initializer}\n    if value:\n        use(value)\n"
    canonical = (
        source.replace(f"= {initializer}\n", "= None\n")
        if initializer in {"{}", "None"}
        else source
    )
    assert mutated._erase_unobservable(source, context="") == ast.dump(
        ast.parse(canonical),
    )


def test_unsupported_function_does_not_stop_later_local_normalization() -> None:
    source = (
        "def unsupported():\n    return locals()\n"
        "def supported():\n    value = {}\n    if value:\n        use(value)\n"
    )
    assert _only_unobservable(source, source.replace("value = {}", "value = None"))


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ("np.zeros(3, dtype=np.float64)", "np.zeros(3, dtype=None)", True),
        ("np.zeros(3, dtype=np.float64)", "np.zeros(3)", True),
        ("np.ones(3, dtype=numpy.float64)", "np.ones(3)", True),
        ("np.empty(3, dtype=np.float64)", "np.empty(3)", True),
        ("np.zeros(3, np.float64)", "np.zeros(3, None)", True),
        ("np.zeros(3, dtype=np.float32)", "np.zeros(3)", False),
        ("np.zeros(3, dtype=np.float64)", "np.zeros(4)", False),
        ("other.zeros(3, dtype=np.float64)", "other.zeros(3)", False),
        (
            "np.full(3, np.nan, dtype=np.float32)",
            "np.full(3, None, dtype=np.float32)",
            True,
        ),
        ("np.full(3, numpy.nan, np.float64)", "np.full(3, None, np.float64)", True),
        (
            "np.full(3, np.nan, dtype=np.int64)",
            "np.full(3, None, dtype=np.int64)",
            False,
        ),
        ("np.full(3, np.nan)", "np.full(3, None)", False),
        (
            "np.full(3, np.nan, dtype=np.float32)",
            "np.full(3, 0, dtype=np.float32)",
            False,
        ),
        (
            "other.full(3, np.nan, dtype=np.float32)",
            "other.full(3, None, dtype=np.float32)",
            False,
        ),
        ("np.full_like(x, np.nan)", "np.full_like(x, None)", False),
        ("np.arange(0.5, 3, dtype=np.int64)", "np.arange(0.5, 3)", False),
        ("np.arange(3, dtype='float32')", "np.arange(3)", False),
        ("np.arange(3, dtype=kind)", "np.arange(3)", False),
        ("np.float32(np.nan)", "np.float32(None)", True),
        ("np.float64(np.nan)", "np.float64(None)", True),
        ("np.float16(np.nan)", "np.float16(None)", True),
        ("np.float32()", "np.float32(None)", False),
        ("np.int64(np.nan)", "np.int64(None)", False),
        ("other.float32(np.nan)", "other.float32(None)", False),
        ("np.float32(np.nan, **options)", "np.float32(None, **options)", False),
        ("x.astype(np.float64)", "x.astype(None)", True),
        ("x.astype(np.float32)", "x.astype(None)", False),
        ("x.astype(np.float64, copy=False)", "x.astype(None, copy=False)", True),
        ("x.astype(np.float32, copy=False)", "x.astype(np.float32, copy=None)", False),
        ("x.astype(np.float32, copy=False)", "x.astype(np.float32, copy=True)", False),
        ("x.astype(np.float32, copy=False)", "x.astype(np.float32)", False),
        ("x.astype(kind, copy=False)", "x.astype(kind, copy=None)", False),
        ("other.convert(np.float64)", "other.convert(None)", False),
        ("x.astype(dtype=np.float64)", "x.astype(dtype=None)", True),
        ("np.zeros(dtype=np.float64)", "np.zeros(dtype=None)", True),
        (
            "np.full(3, np.nan, dtype=np.float16)",
            "np.full(3, None, dtype=np.float16)",
            True,
        ),
        (
            "np.full(3, fill_value=np.nan, dtype=np.float32)",
            "np.full(3, fill_value=None, dtype=np.float32)",
            True,
        ),
        ("np.full(3, dtype=np.float32)", "np.full(3, dtype=np.float64)", False),
        ("np.full(dtype=np.float32)", "np.full(dtype=np.float64)", False),
        ("np.zeros(3, dtype=np.float64, **options)", "np.zeros(3, **options)", False),
        ("np.zeros(*args, dtype=np.float64)", "np.zeros(*args)", False),
        ("np.zeros(3, np.float64, dtype=None)", "np.zeros(3, np.float64)", False),
        ("np.ones(3, np.float64, dtype=None)", "np.ones(3, np.float64)", False),
        ("np.empty(3, np.float64, dtype=None)", "np.empty(3, np.float64)", False),
        ("x.astype(np.float64, dtype=np.float64)", "x.astype(None)", False),
        (
            "np.full(3, np.nan, np.float32, dtype=np.float32)",
            "np.full(3, None, np.float32)",
            False,
        ),
        ("np.zeros(3, dtype=None, dtype=None)", "np.zeros(3)", False),
        ("np.arange(3, dtype=None)", "np.arange(3)", True),
    ],
)
def test_only_equivalent_numpy_defaults_are_dropped(
    before: str,
    after: str,
    expected: bool,
) -> None:
    assert _only_unobservable(before, after) is expected


@pytest.mark.parametrize(
    "source",
    [
        "np.zeros(3, shape=3, dtype=np.float64)",
        "np.zeros(3, np.float64, dtype=np.float64)",
        "np.full(3, np.nan, shape=3, dtype=np.float32)",
        "np.full(3, np.nan, fill_value=np.nan, dtype=np.float32)",
        "np.full(3, np.nan, np.float32, dtype=np.float32)",
        "x.astype(np.float64, dtype=np.float64)",
    ],
)
def test_duplicate_numpy_bindings_preserve_the_original_ast(source: str) -> None:
    assert mutated._erase_unobservable(source, context="") == ast.dump(
        ast.parse(source),
    )


@pytest.mark.parametrize(
    ("bounds", "setup", "expected"),
    [
        ("3", "", True),
        ("-3, 7, 2", "", True),
        ("len(rows)", "", True),
        ("size", "    size = len(rows)\n", True),
        ("window.start, len(rows)", "    window = self.window()\n", False),
        ("window.stop, len(rows)", "    window = self.window()\n", False),
        ("unknown, len(rows)", "", False),
        ("0.5, len(rows)", "", False),
        ("len(rows)", "    len = custom_length\n", False),
        ("window.start, len(rows)", "    window = self.unknown()\n", False),
        (
            "window.start, len(rows)",
            "    window = self.window()\n    window = other\n",
            False,
        ),
        ("3, **options", "", False),
        ("3, like=other", "", False),
        ("3, step=0.5", "", False),
        ("0, 3, 1, 2", "", False),
        ("3 + unknown", "", False),
        ("unknown + 3", "", False),
        ("len(rows) + 1", "", False),
        ("size", "    size = 9223372036854775808\n", False),
        ("size", "    size = 3\n", True),
        ("int(3)", "", True),
        ("int(value)", "", False),
        ("9223372036854775807", "", True),
        ("9223372036854775808", "", False),
        ("-9223372036854775808", "", True),
        ("-9223372036854775809", "", False),
        ("True", "", False),
        ("2 * len(rows)", "", False),
        ("len(rows) - len(rows)", "", True),
        ("3 // 2", "", False),
    ],
)
def test_integer_arange_defaults_require_proven_integer_bounds(
    bounds: str,
    setup: str,
    expected: bool,
) -> None:
    context = """class Window:
    start: int
    stop: float

class Builder:
    def window(self) -> Window: ...
"""
    before = (
        f"def f(self, rows):\n{setup}    return np.arange({bounds}, dtype=np.int64)\n"
    )
    context += "\n" + textwrap.indent(before, "    ")
    after = before.replace(", dtype=np.int64", "")
    equivalent = expected and np.dtype(np.intp) == np.dtype(np.int64)
    assert _only_unobservable(before, after, context=context) is equivalent
    assert _only_unobservable(after, before, context=context) is equivalent


@pytest.mark.parametrize(
    ("source", "expressions"),
    [
        ("def f(n: int):\n    return n\n", ()),
        ("def f(n: float):\n    return n\n", ()),
        (
            "def f(n: int):\n    def inner(n: int):\n        return n\n    return n\n",
            (),
        ),
        ("def f():\n    import n\n    return n\n", ()),
        ("def f():\n    import n\n    n = 3\n    return n\n", ()),
        ("def f():\n    n = 3\n    import n\n    return n\n", ()),
        ("def f():\n    import n\n    n = 3\n    n = 4\n    return n\n", ()),
        ("def f():\n    import n\n    import n\n    n = 3\n    return n\n", ()),
        ("def f(n: int):\n    n = 0.5\n    return n\n", ()),
        ("def f(n: int):\n    n = 3\n    return n\n", ()),
        ("def f(rows):\n    n = len(rows)\n    m = n + 1\n    return m\n", ("n",)),
        ("def f(rows):\n    rows.size = 0\n    n = int(3.5)\n    return n\n", ()),
        (
            "def f(rows):\n    n = 0.5\n    n = 2\n    m = len(rows)\n    return m\n",
            ("m",),
        ),
    ],
)
def test_integer_facts_preserve_single_assignment_and_load_context(
    source: str,
    expressions: tuple[str, ...],
) -> None:
    known = mutated._integer_expressions(ast.parse(source), context="")
    assert set(known) == {
        "len",
        "int",
        *(ast.dump(ast.parse(value, mode="eval").body) for value in expressions),
    }


@pytest.mark.parametrize(
    ("source", "builtin"),
    [
        ("import len\n", "len"),
        ("import len.other\n", "len"),
        ("import other as len\n", "len"),
        ("from other import len\n", "len"),
        ("from other import custom as int\n", "int"),
        ("import len\nimport len\n", "len"),
    ],
)
def test_imports_shadow_integer_builtins(source: str, builtin: str) -> None:
    tree = ast.parse(source)
    assert builtin not in mutated._integer_expressions(tree, context="")


@pytest.mark.parametrize(
    "binding",
    [
        "def len(rows):\n    return 3.5\n",
        "len = custom_length\n",
        "from custom import len\n",
        "import custom as len\n",
        "from custom import *\n",
    ],
)
def test_arange_equivalence_respects_module_builtin_bindings(binding: str) -> None:
    before = "def f(rows):\n    return np.arange(len(rows), dtype=np.int64)\n"
    after = before.replace(", dtype=np.int64", "")
    context = binding + before
    assert not _only_unobservable(before, after, context=context)
    assert not _only_unobservable(after, before, context=context)


@pytest.mark.parametrize("bounds", ["*args", "0, 3, 1, np.int64", "3, dtype=None"])
def test_arange_default_removal_preserves_positional_dtype_binding(bounds: str) -> None:
    assert not _only_unobservable(
        f"np.arange({bounds}, dtype=None)",
        f"np.arange({bounds})",
    )


def test_arange_equivalence_preserves_out_of_range_integer_behavior() -> None:
    assert np.arange(2**63, 2**63 + 2).dtype != np.dtype(np.int64)
    with pytest.raises(OverflowError):
        np.arange(2**63, 2**63 + 2, dtype=np.int64)
    assert not _only_unobservable(
        "np.arange(9223372036854775808, 9223372036854775810, dtype=np.int64)",
        "np.arange(9223372036854775808, 9223372036854775810)",
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("3", (3, 3)),
        ("True", None),
        ("len(rows)", (0, sys.maxsize)),
        ("len(rows, other)", None),
        ("len(rows=rows)", None),
        ("int(3)", (3, 3)),
        ("int(value)", None),
        ("int()", None),
        ("+len(rows)", (0, sys.maxsize)),
        ("-len(rows)", (-sys.maxsize, 0)),
        ("~len(rows)", (~sys.maxsize, -1)),
        ("not 3", None),
        ("len(rows) + 2", (2, sys.maxsize + 2)),
        ("3 - len(rows)", (3 - sys.maxsize, 3)),
        ("-3 * len(rows)", (-3 * sys.maxsize, 0)),
        ("unknown + 3", None),
        ("3 + unknown", None),
        ("3 // 2", None),
        ("obj.length()", None),
        ("len(rows) + len(other)", (0, 2 * sys.maxsize)),
        ("len(rows) - 3", (-3, sys.maxsize - 3)),
        ("len(rows) * len(other)", (0, sys.maxsize * sys.maxsize)),
    ],
)
def test_integer_ranges_preserve_arithmetic_limits(
    expression: str,
    expected: tuple[int, int] | None,
) -> None:
    tree = ast.parse(expression)
    known = mutated._integer_expressions(tree, context="")
    assert (
        mutated._integer_range(ast.parse(expression, mode="eval").body, known=known)
        == expected
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("-9223372036854775808", (-(1 << 63), -(1 << 63))),
        ("-9223372036854775809", None),
        ("9223372036854775807", ((1 << 63) - 1, (1 << 63) - 1)),
        ("9223372036854775808", None),
        ("-len(rows) - 2", None),
    ],
)
def test_assigned_integer_ranges_observe_int64_boundaries(
    expression: str,
    expected: tuple[int, int] | None,
) -> None:
    source = f"def f(rows):\n    n = {expression}\n    return n\n"
    known = mutated._integer_expressions(ast.parse(source), context="")
    assert known.get(ast.dump(ast.parse("n", mode="eval").body)) == expected
    assert known["len"] == (0, sys.maxsize)
    assert known["int"] == (0, sys.maxsize)


def test_arange_integer_ranges_check_the_lower_bound() -> None:
    before = "np.arange(-len(rows) - 2, 0, dtype=np.int64)"
    assert not _only_unobservable(before, before.replace(", dtype=np.int64", ""))


def test_unobservable_comparison_defaults_to_no_module_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contexts: list[str] = []
    real = mutated._erase_unobservable

    def erase(code: str, *, context: str) -> str:
        contexts.append(context)
        return real(code, context=context)

    monkeypatch.setattr(mutated, "_erase_unobservable", erase)

    assert not _only_unobservable("return 1", "return 2")
    assert contexts == ["", ""]


@pytest.mark.parametrize("docstring", ["", '    """Contract."""\n'])
def test_record_integer_annotations_do_not_prove_int64_bounds(docstring: str) -> None:
    source = (
        f"def f(self, rows):\n{docstring}"
        "    window = self.window()\n"
        "    return np.arange(window.start, len(rows), dtype=np.int64)\n"
    )
    context = (
        "class Window:\n    start: int\n    stop: float\n\n"
        "class Unrelated:\n    def window(self) -> Unknown: ...\n\n"
        "class Builder:\n    def window(self) -> Window: ...\n"
        + textwrap.indent(source, "    ")
    )
    known = mutated._integer_expressions(ast.parse(source), context=context)
    assert set(known) == {"len", "int"}
    after = source.replace("dtype=np.int64", "dtype=None")
    assert not _only_unobservable(source, after, context=context)
    cast_source = source.replace(
        "return np.arange",
        "return cast(object, np.arange",
    ).replace("dtype=np.int64)", "dtype=np.int64))")
    context = context.replace(
        textwrap.indent(source, "    "),
        textwrap.indent(cast_source, "    "),
    )
    assert _only_unobservable(
        cast_source,
        cast_source.replace("cast(object,", "cast(None,"),
        context=context,
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_numpy_default_rewrites_preserve_values_dtype_and_aliasing(
    dtype: type[np.float16 | np.float32 | np.float64],
) -> None:
    values = np.asarray([-np.inf, -0.0, 0.0, 0.1, np.inf, np.nan], dtype=dtype)
    explicit = values.astype(np.float64)
    default = values.astype(None)
    np.testing.assert_array_equal(explicit, default, strict=True)
    np.testing.assert_array_equal(explicit.view(np.uint64), default.view(np.uint64))
    assert values.astype(dtype, copy=False) is values
    assert values.astype(dtype, copy=True) is not values
    explicit_nan = np.full(3, np.nan, dtype=dtype)
    default_nan = np.full(3, None, dtype=dtype)
    np.testing.assert_array_equal(
        np.asarray([dtype(np.nan)]).view(np.uint8),
        np.asarray([dtype(None)]).view(np.uint8),
    )
    np.testing.assert_array_equal(explicit_nan, default_nan, strict=True)
    np.testing.assert_array_equal(
        explicit_nan.view(np.uint8),
        default_nan.view(np.uint8),
    )
    np.testing.assert_array_equal(
        np.zeros(3, dtype=np.float64),
        np.zeros(3),
        strict=True,
    )


@pytest.mark.parametrize(
    ("source", "canonical"),
    [
        ("x = cast(int, y)", "x = cast(None, y)"),
        ('x = r.headers["Content-Length"]', 'x = r.headers["content-length"]'),
        ('p.add(help="Rows")', "p.add(help=None)"),
        ("f(ensure_ascii=False)", "f(ensure_ascii=None)"),
        (
            'x = (__doc__ or "").split("\\n", 2)[2]',
            'x = (__doc__ or None).split("\\n", 2)[2]',
        ),
        (
            'x = (__doc__ or "" or "").split("\\n", 2)[2]',
            'x = (__doc__ or "" or None).split("\\n", 2)[2]',
        ),
        ("x.astype(dtype=np.float64)", "x.astype(dtype=None)"),
        ("np.zeros(3, np.float64)", "np.zeros(3, None)"),
        (
            "np.full(3, fill_value=np.nan, dtype=np.float32)",
            "np.full(3, fill_value=None, dtype=np.float32)",
        ),
    ],
)
def test_normalization_preserves_the_canonical_ast_shape(
    source: str,
    canonical: str,
) -> None:
    assert mutated._erase_unobservable(source, context="") == ast.dump(
        ast.parse(canonical),
    )


@pytest.mark.parametrize(
    ("source", "member"),
    [
        ("np.zeros", "zeros"),
        ("numpy.float64", "float64"),
        ("other.zeros", ""),
        ("np", ""),
    ],
)
def test_numpy_members_require_an_explicit_numpy_namespace(
    source: str,
    member: str,
) -> None:
    assert mutated._numpy_member(ast.parse(source, mode="eval").body) == member


@pytest.mark.parametrize(
    ("source", "name"),
    [
        ("typing.cast(int, x)", "cast"),
        ("cast(int, x)", "cast"),
        ("casts[0](int, x)", ""),
        ("make()(int, x)", ""),
    ],
)
def test_the_callee_is_the_bare_name_or_empty(source: str, name: str) -> None:
    """A callee that is neither a name nor an attribute names nothing."""
    call = ast.parse(source, mode="eval").body
    assert isinstance(call, ast.Call)
    assert mutated._callee(call) == name


@pytest.mark.cli_git
def test_broad_run_uses_paired_tests_and_unmutated_support(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(
        tmp_path,
        body=(
            "from functools import cache\nfrom helper import increment\n"
            "@cache\ndef earlier(x):\n    return x + 1\n"
            "def foo(x):\n    return increment(x) + 1\n"
        ),
    )
    _runnable(root, source_paths='["."]')
    _git(root, "init", "-q")
    with (root / "pyproject.toml").open("a") as handle:
        handle.write('[tool.coverage.run]\nomit = ["*/pkg/*"]\n')
    (root / "pkg/__init__.py").touch()
    (root / "pkg/link.py").symlink_to("mod.py")
    (root / "package_link").symlink_to("pkg", target_is_directory=True)
    (root / "helper.py").write_text(
        "from pathlib import Path\ndef increment(x):\n"
        "    return x + int(Path('support/offset.txt').read_text())\n",
    )
    (root / "support").mkdir()
    (root / "support/offset.txt").write_text("1")
    (root / "conftest.py").write_text(
        "import pytest\n@pytest.fixture\ndef number():\n    return 2\n",
    )
    (root / "pkg/mod_test.py").write_text(
        "from pathlib import Path\ndef test_links():\n"
        "    assert Path('pkg/link.py').is_symlink()\n"
        "    assert Path('package_link').is_symlink()\n",
    )
    (root / "pkg/mod_extra_test.py").write_text(
        "from pkg.mod import foo\ndef test_foo(number):\n    assert foo(number) == 5\n",
    )
    (root / "unrelated_test.py").write_text("raise RuntimeError('must not collect')\n")
    (root / "pkg/mod.py").write_text(
        (root / "pkg/mod.py").read_text().replace("+ 1", "+ 2"),
    )
    run = _Mutmut()
    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])

    assert mutated.main() == 0
    assert not (root / "mutants").exists()
    # The paired tests alone, among the support they read and the links they check.
    assert run.tests == [["pkg/mod_extra_test.py", "pkg/mod_test.py"]]
    (layout,) = run.layouts
    assert {
        "conftest.py",
        "helper.py",
        "support/offset.txt",
        "pkg/link.py -> mod.py",
        "package_link -> pkg",
    } <= layout


@pytest.mark.cli_git
@pytest.mark.parametrize("module", ["pkg/__init__.py", "docs.example/mod.py"])
def test_source_paths_survive_mutant_name_normalization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    module: str,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    _runnable(root, source_paths='["."]')
    _git(root, "init", "-q")
    source = root / module
    source.parent.mkdir(exist_ok=True)
    source.write_text("def foo(x):\n    return x + 1\n")
    import_name = module.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
    source.with_name(f"{source.stem}_test.py").write_text(
        "import importlib.util\nfrom pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('{import_name}', Path(__file__).with_name('{source.name}'))\n"
        "sample = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(sample)\n"
        "def test_foo():\n    assert sample.foo(2) == 3\n",
    )
    monkeypatch.setattr(mutated, "_run_mutmut", _Mutmut())
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", module])

    # Zero also proves a mutant of foo ran: an unchecked function fails.
    assert mutated.main() == 0


def test_main_emits_selected_filters_without_running_mutmut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """The explain and emit branches report selected candidates."""
    monkeypatch.chdir(tmp_path)

    def mutable_sources(*_args: object, **_kwargs: object) -> object:
        return ("pkg",)

    monkeypatch.setattr(mutated, "mutable_sources", mutable_sources)

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return ("pkg.mod.x_f__mutmut_*",)

    monkeypatch.setattr(mutated, "function_filters", function_filters)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--emit", "filters", "--explain", "pkg/mod.py"],
    )
    assert mutated.main() == 0
    output = capfd.readouterr()
    assert output.out == "pkg.mod.x_f__mutmut_*\n"
    assert "1 file(s) -> 1 function(s)" in output.err


@pytest.mark.parametrize(
    ("most", "message"),
    [("1", "[mutated] 1 selected; 2 skipped (seed 'S')\n"), ("3", "")],
)
def test_main_reports_how_many_functions_the_sample_skipped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    most: str,
    message: str,
) -> None:
    root = _repo(
        tmp_path,
        body="".join(f"def {n}(x):\n    return x + 1\n" for n in "abc"),
    )
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mutated",
            *("--emit", "filters", "--seed", "S"),
            *("--max-functions-sampled", most, "pkg/mod.py"),
        ],
    )

    assert mutated.main() == 0
    assert capsys.readouterr().err == message


@pytest.mark.parametrize(
    "budget",
    [(1, 1, 1), (3, 1, 2), (16, 8, 2), (40, 16, 2), (64, 16, 2)],
)
def test_main_runs_each_file_alone_within_the_worker_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    budget: tuple[int, int, int],
) -> None:
    """Every file is its own shard; the budget splits across shards, at most 16 each."""
    workers, children, parallel = budget
    monkeypatch.chdir(tmp_path)

    def mutable_sources(*_args: object, **_kwargs: object) -> object:
        return ("pkg",)

    monkeypatch.setattr(mutated, "mutable_sources", mutable_sources)
    filters = ("pkg.a.x_f__mutmut_*", "pkg.b.x_f__mutmut_*", "pkg.b.x_g__mutmut_*")
    selected: list[tuple[Path, list[str], tuple[str, ...], int]] = []

    def select(
        root: Path,
        *,
        files: list[str],
        sources: tuple[str, ...],
        workers: int,
    ) -> tuple[str, ...]:
        selected.append((root, files, sources, workers))
        return filters

    monkeypatch.setattr(mutated, "function_filters", select)
    shards: list[tuple[Path, Shard, Path, int, float | None]] = []

    def run(
        root: Path,
        *,
        shard: Shard,
        snapshot: Path,
        template: Path,
        workers: int,
        timeout_sec: float | None,
    ) -> ShardReport:
        del template
        shards.append((root, shard, snapshot, workers, timeout_sec))
        return ShardReport(source=shard.source)

    monkeypatch.setattr(mutated, "run_shard", run)

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)
    sizes: list[int] = []

    def pool(*, max_workers: int) -> ThreadPoolExecutor:
        sizes.append(max_workers)
        return ThreadPoolExecutor(max_workers=max_workers)

    monkeypatch.setattr(mutated, "ThreadPoolExecutor", pool)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mutated",
            "--workers",
            str(workers),
            "--timeout-sec",
            "12",
            "--explain",
            "pkg/a.py",
            "pkg/b.py",
        ],
    )

    assert mutated.main() == 0
    assert {timeout for *_, timeout in shards} == {12.0}

    assert (
        f"[mutated] 2 file(s), {parallel} at a time x {children} worker(s)\n"
        in capsys.readouterr().err
    )
    assert {root for root, *_ in shards} == {tmp_path}
    assert selected == [(tmp_path, ["pkg/a.py", "pkg/b.py"], ("pkg",), workers)]
    assert sorted((shard for _, shard, *_ in shards), key=lambda s: s.source) == [
        Shard(source="pkg/a.py", filters=("pkg.a.x_f__mutmut_*",)),
        Shard(
            source="pkg/b.py",
            filters=("pkg.b.x_f__mutmut_*", "pkg.b.x_g__mutmut_*"),
        ),
    ]
    assert {used for *_, used, _ in shards} == {children}
    assert sizes == [parallel]
    assert len({snapshot for _, _, snapshot, *_ in shards}) == 2


def test_paired_tests_are_the_sidecars_under_the_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolved against ``root``, not the cwd, and without a subprocess."""
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    for name in (
        "mod_test.py",
        "test_mod.py",
        "mod_exec_test.py",
        "test_mod_delivery.py",
        "mod_detail.py",
        "mod_detail_extra_test.py",
        "modular_test.py",
    ):
        (root / "pkg" / name).touch()
    monkeypatch.chdir(tmp_path)

    def refuse(*args: object, **kwargs: object) -> NoReturn:
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(subprocess, "run", refuse)

    assert mutated._paired_tests(root, sources=("pkg/mod.py",)) == (
        "pkg/mod_exec_test.py",
        "pkg/mod_test.py",
        "pkg/test_mod.py",
        "pkg/test_mod_delivery.py",
    )
    assert Path.cwd() == tmp_path


def test_paired_tests_ask_the_index_for_depth_zero_nodeids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without an index any arguments fall back to sidecars, so pin the call."""
    seen: list[tuple[object, ...]] = []

    def harvest(db: Path, *, changed: list[str], depth: int, emit: str) -> list[str]:
        seen.append((db, changed, depth, emit, Path.cwd()))
        return ["t"]

    monkeypatch.setattr(mutated, "harvest", harvest)

    assert mutated._paired_tests(tmp_path, sources=("a.py",)) == ("t",)
    assert seen == [(Path(".codegraph/codegraph.db"), ["a.py"], 0, "nodeids", tmp_path)]


@pytest.mark.parametrize("output", [None, ""])
def test_an_unavailable_graph_reports_the_sidecar_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output: str | None,
) -> None:
    query_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def query(*args: object, **kwargs: object) -> object:
        query_calls.append((args, kwargs))
        return output

    monkeypatch.setattr(mutated, "output_argv", query)

    assert mutated._affected(tmp_path, files=["a.py"], depth=1, emit="nodeids") == []
    (call,) = query_calls
    assert cast(list[str], call[0][0])[:-1] == [
        sys.executable,
        "-m",
        "codedoctor.affected",
        "--depth",
        "1",
        "--emit",
        "nodeids",
        "--",
    ]
    assert capsys.readouterr().err == (
        "mutation: dependency graph unavailable; using sidecars\n"
    )


def test_filters_skip_tests_and_paths_outside_the_sources(tmp_path: Path) -> None:
    source = tmp_path / "pkg" / "mod.py"
    source.parent.mkdir()
    source.write_text("def f():\n    return 1\n")
    (tmp_path / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["pkg"]\n')
    assert function_filters(
        tmp_path,
        files=["pkg/mod.py", "pkg/mod_test.py", "other.py"],
        sources=("pkg",),
    ) == ("pkg.mod.x_f__mutmut_*",)


@pytest.mark.parametrize("vendored", ["third_party", "typings/stubs", ".export"])
def test_filters_skip_vendored_trees(tmp_path: Path, vendored: str) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg" / vendored).mkdir(parents=True)
    (root / "pkg" / vendored / "lib.py").write_text(_TWO_FUNCTIONS)

    assert (
        function_filters(root, files=[f"pkg/{vendored}/lib.py"], sources=("pkg",)) == ()
    )


@pytest.mark.parametrize("directory", ["typings", "pkg/typings", "pkg/stubs"])
@pytest.mark.parametrize("most", [None, 1])
def test_selection_keeps_packaging_runtime_outside_the_stub_tree(
    tmp_path: Path,
    directory: str,
    most: int | None,
) -> None:
    root = _repo(tmp_path, body="")
    _runnable(root, source_paths='["."]')
    runtime = root / directory / "hatch_build.py"
    runtime.parent.mkdir(parents=True, exist_ok=True)
    runtime.write_text("def layout(paths):\n    return sorted(paths)\n")
    placeholder = root / "pkg/typings/stubs/library/__init__.py"
    placeholder.parent.mkdir(parents=True, exist_ok=True)
    placeholder.write_text(_TWO_FUNCTIONS)

    assert mutated.select_functions(
        root,
        files=[
            runtime.relative_to(root).as_posix(),
            placeholder.relative_to(root).as_posix(),
        ],
        sources=(".",),
        seed="",
        rate=1,
        most=most,
    ) == ((f"{directory.replace('/', '.')}.hatch_build.x_layout__mutmut_*",), 1)


_SAMPLED = """\
def first(value):
    return value + 1


def stub(value):
    ...


class Holder:
    def method(self, value):
        return value - 1

    def declared(self):
        pass


def second(value):
    return value * 2
"""


@pytest.fixture
def sampled_filters(monkeypatch: pytest.MonkeyPatch) -> None:
    """Supply mutmut's known answers; selection still parses and checks each file."""
    filters: dict[str, tuple[str, ...]] = {
        f"pkg/{name}.py": (
            f"pkg.{name}.x_first__mutmut_*",
            f"pkg.{name}.x{CLASS_NAME_SEPARATOR}{owner}{CLASS_NAME_SEPARATOR}method__mutmut_*",
            f"pkg.{name}.x_second__mutmut_*",
        )
        for name, owner in (("mod", "Holder"), ("a", "A"), ("b", "B"), ("c", "C"))
    }
    filters["pkg/broken.py"] = ()

    def file_filters(path: str, *, root: Path) -> tuple[str, ...]:
        del root
        return filters[path]

    monkeypatch.setattr(mutated, "_file_filters", file_filters)


@pytest.mark.usefixtures("sampled_filters")
@pytest.mark.parametrize("seed", ["", "1", "2", "3", "seven"])
@pytest.mark.parametrize(
    ("rate", "most"),
    [(1.0, 1), (1.0, 2), (0.5, 2), (0.3, 1), (1.0, 9)],
)
def test_a_capped_sample_checks_lazily_and_matches_the_full_one(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    seed: str,
    rate: float,
    most: int,
) -> None:
    """Parse-ranked selection returns the sample of every mutable function.

    Stubs parse as functions but are never mutable, so the lazy path must skip
    them and keep walking, and never pick fewer than the full path would.
    """
    root = _repo(tmp_path, body=_SAMPLED)
    for name in "abc":
        (root / f"pkg/{name}.py").write_text(_SAMPLED.replace("Holder", name.upper()))
    files = ["pkg/mod.py", *(f"pkg/{n}.py" for n in "abc")]
    full = function_filters(root, files=files, sources=("pkg",))
    expected = sample(
        full,
        seed=seed,
        size=sample_size(len(full), rate=rate, most=most),
    )
    checked: list[list[str]] = []
    real = mutated.function_filters

    def spy(
        project: Path,
        *,
        files: list[str],
        sources: tuple[str, ...],
        workers: int = 1,
    ) -> tuple[str, ...]:
        checked.append(files)
        return real(project, files=files, sources=sources, workers=workers)

    monkeypatch.setattr(mutated, "function_filters", spy)

    filters, _ = mutated.select_functions(
        root,
        files=files,
        sources=("pkg",),
        seed=seed,
        rate=rate,
        most=most,
        workers=1,
    )

    assert filters == expected
    if most == 1:
        assert sum(map(len, checked)) < len(files)


@pytest.mark.usefixtures("sampled_filters")
def test_a_cap_above_the_mutable_count_keeps_every_mutable_function(
    tmp_path: Path,
) -> None:
    """The ranking runs out before the cap: the sample is the rate of what exists."""
    root = _repo(tmp_path, body=_SAMPLED)
    (root / "pkg/broken.py").write_text("def broken(:\n")
    files = ["pkg/mod.py", "pkg/broken.py"]
    full = function_filters(root, files=files, sources=("pkg",))

    assert mutated.select_functions(
        root,
        files=files,
        sources=("pkg",),
        seed="",
        rate=0.5,
        most=9,
    ) == (sample(full, seed="", size=2), 3)


@pytest.mark.usefixtures("sampled_filters")
def test_an_uncapped_sample_checks_every_file(tmp_path: Path) -> None:
    root = _repo(tmp_path, body=_SAMPLED)
    full = function_filters(root, files=["pkg/mod.py"], sources=("pkg",))
    assert mutated.select_functions(
        root,
        files=["pkg/mod.py"],
        sources=("pkg",),
        seed="",
        rate=0.5,
        most=None,
    ) == (sample(full, seed="", size=2), 3)


_MANY = "".join(f"def f{n}(value):\n    return value + {n}\n\n\n" for n in range(12))


def _changed_repo(tmp_path: Path, *, project: str = "") -> Path:
    """Return a project, at ``project`` in a git root, whose ``f7`` changed since ``HEAD``."""
    root = _repo(tmp_path / project, body=_MANY)
    shutil.rmtree(root / ".git")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    source = root / "pkg/mod.py"
    source.write_text(_MANY.replace("value + 7\n", "value + 70\n"))
    return root


def test_the_functions_a_change_touched_are_named(tmp_path: Path) -> None:
    root = _changed_repo(tmp_path)
    (root / "pkg/new.py").write_text("def g(value):\n    return value\n")

    assert mutated.changed_functions(
        root,
        base="HEAD",
        files=["pkg/mod.py", "pkg/new.py"],
    ) == frozenset({"pkg.mod.x_f7__mutmut_*", "pkg.new.x_g__mutmut_*"})


def test_a_new_file_that_does_not_parse_names_no_function(tmp_path: Path) -> None:
    root = _changed_repo(tmp_path)
    (root / "pkg/broken.py").write_text("def broken(:\n")

    assert mutated.changed_functions(
        root,
        base="HEAD",
        files=["pkg/mod.py", "pkg/broken.py"],
    ) == frozenset({"pkg.mod.x_f7__mutmut_*"})


def test_no_python_file_needs_no_diff(tmp_path: Path) -> None:
    """``tmp_path`` is no git checkout, so running git here would raise."""
    assert (
        mutated.changed_functions(tmp_path, base="HEAD", files=["README.md"])
        == frozenset()
    )


@pytest.mark.parametrize(
    "setting",
    ["diff.noprefix", "diff.mnemonicPrefix", "diff.external"],
)
def test_a_users_diff_settings_do_not_hide_a_change(
    tmp_path: Path,
    setting: str,
) -> None:
    """Each rewrites the ``+++ b/`` line, or the whole diff, that is parsed."""
    root = _changed_repo(tmp_path)
    _git(root, "config", setting, "true")

    assert mutated.changed_functions(root, base="HEAD", files=["pkg/mod.py"]) == {
        "pkg.mod.x_f7__mutmut_*",
    }


def test_a_users_text_conversion_does_not_hide_a_change(tmp_path: Path) -> None:
    """A converted diff numbers the converted lines, not the source's."""
    root = _changed_repo(tmp_path)
    (root / ".git/info").mkdir(exist_ok=True)
    (root / ".git/info/attributes").write_text("*.py diff=blank\n")
    _git(root, "config", "diff.blank.textconv", "true")

    assert mutated.changed_functions(root, base="HEAD", files=["pkg/mod.py"]) == {
        "pkg.mod.x_f7__mutmut_*",
    }


_CLASS_THEN_FUNCTION = """\
class Holder:
    LIMIT = 1
    def method(self):
        return 1
def f(value):
    return value
TOP = 1
"""


def test_a_change_names_the_method_it_touched_and_not_the_function_before_it(
    tmp_path: Path,
) -> None:
    """The method follows a class attribute; ``f`` ends the line before ``TOP``."""
    root = _repo(tmp_path, body=_CLASS_THEN_FUNCTION)
    shutil.rmtree(root / ".git")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "base")
    (root / "pkg/mod.py").write_text(
        _CLASS_THEN_FUNCTION.replace("return 1", "return 2").replace(
            "TOP = 1",
            "TOP = 2",
        ),
    )

    assert mutated.changed_functions(root, base="HEAD", files=["pkg/mod.py"]) == {
        f"pkg.mod.x{CLASS_NAME_SEPARATOR}Holder{CLASS_NAME_SEPARATOR}method__mutmut_*",
    }


def test_a_change_is_found_in_a_project_below_the_git_root(tmp_path: Path) -> None:
    """Git names paths from its root; the project names them from its own."""
    root = _changed_repo(tmp_path, project="sub")

    assert mutated.changed_functions(root, base="HEAD", files=["pkg/mod.py"]) == {
        "pkg.mod.x_f7__mutmut_*",
    }


@pytest.mark.parametrize("most", [1, None])
@pytest.mark.parametrize("seed", ["", "1", "2", "seven"])
def test_a_changed_function_is_sampled_before_any_other(
    tmp_path: Path,
    most: int | None,
    seed: str,
) -> None:
    """Whatever the seed, the cap goes first to what the change touched."""
    root = _changed_repo(tmp_path)
    preferred = mutated.changed_functions(root, base="HEAD", files=["pkg/mod.py"])

    filters, _ = mutated.select_functions(
        root,
        files=["pkg/mod.py"],
        sources=("pkg",),
        seed=seed,
        rate=1 / 12,
        most=most,
        preferred=preferred,
    )

    assert filters == ("pkg.mod.x_f7__mutmut_*",)


def test_without_a_base_every_function_is_as_likely_as_any() -> None:
    """Run by hand, nothing is preferred: the sample is the seeded one alone."""
    parser = argparse.ArgumentParser()
    flags, _ = mutated._parse_args(parser, ["pkg"])
    assert flags.prefer_changed is None
    flags, _ = mutated._parse_args(
        argparse.ArgumentParser(),
        ["--prefer-changed", "HEAD"],
    )
    assert flags.prefer_changed == "HEAD"


@pytest.mark.parametrize(
    ("from_ref", "base"),
    [(None, "HEAD"), ("", "HEAD"), ("abc123", "abc123")],
    ids=["commit", "commit-empty", "range"],
)
def test_a_hook_prefers_what_pre_commit_checks(
    monkeypatch: pytest.MonkeyPatch,
    from_ref: str | None,
    base: str,
) -> None:
    """A commit checks the change since ``HEAD``; ``--from-ref`` names its own start.

    Pre-commit appends file names after the hook's flags; each stays a file.
    """
    if from_ref is None:
        monkeypatch.delenv("PRE_COMMIT_FROM_REF", raising=False)
    else:
        monkeypatch.setenv("PRE_COMMIT_FROM_REF", from_ref)

    flags, _ = mutated._parse_args(
        argparse.ArgumentParser(),
        ["--prefer-changed-in-pre-commit", "pkg/a.py", "pkg/b.py"],
    )

    assert (flags.prefer_changed, flags.paths) == (
        base,
        [Path("pkg/a.py"), Path("pkg/b.py")],
    )


def test_the_usage_names_what_prefer_changed_takes() -> None:
    parser = argparse.ArgumentParser()
    _ = mutated._parse_args(parser, [])
    assert "[--prefer-changed BASE | --prefer-changed-in-pre-commit]" in " ".join(
        parser.format_usage().split(),
    )


def test_a_base_and_pre_commit_s_base_are_not_both_given(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit):
        mutated._parse_args(
            argparse.ArgumentParser(),
            ["--prefer-changed", "HEAD", "--prefer-changed-in-pre-commit"],
        )
    assert "not allowed with argument" in capsys.readouterr().err


def test_a_run_by_hand_has_no_limit_unless_given_one() -> None:
    """The hook gives one so a hung run cannot hold it; a person can wait or stop it."""
    flags, _ = mutated._parse_args(argparse.ArgumentParser(), ["pkg"])
    assert flags.timeout_sec is None
    flags, _ = mutated._parse_args(argparse.ArgumentParser(), ["--timeout-sec", "12"])
    assert flags.timeout_sec == 12.0


def test_parallel_selection_forks_one_process_per_file_up_to_the_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two files are the minimum that distinguishes serial, per-file, and capped pools.
    root = _repo(tmp_path, body="def first():\n    return 1\n")
    (root / "pkg/other.py").write_text("def second():\n    return 2\n")
    pools: list[tuple[int, BaseContext]] = []

    def pool(*, max_workers: int, mp_context: BaseContext) -> ProcessPoolExecutor:
        pools.append((max_workers, mp_context))
        return ProcessPoolExecutor(max_workers=max_workers, mp_context=mp_context)

    monkeypatch.setattr(mutated, "ProcessPoolExecutor", pool)
    files = ["pkg/mod.py", "pkg/other.py"]

    function_filters(root, files=files, sources=("pkg",))
    assert pools == []
    function_filters(root, files=files[:1], sources=("pkg",), workers=4)
    assert pools == []
    function_filters(root, files=files, sources=("pkg",), workers=4)

    ((size, context),) = pools
    assert size == 2
    assert isinstance(context, ForkContext)


def test_copy_snapshot_writes_both_configurations(tmp_path: Path) -> None:
    """Snapshot layout copies the project and rewrites mutmut settings."""
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    snapshot = tmp_path / "snapshot"
    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=("pkg/mod_test.py",),
        template=_template(root, tmp_path),
    )
    assert (snapshot / "pkg/mod.py").is_file()
    assert not (snapshot / "mutants/pkg/mod.py").exists()
    assert mutable_sources(snapshot) == ("pkg/mod.py",)


def test_the_snapshot_overrides_the_projects_selection_settings(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    (root / "pkg/sub").mkdir()
    (root / "pkg/sub/deep.py").write_text(_TWO_FUNCTIONS)
    (root / "pkg/other.py").write_text(_TWO_FUNCTIONS)
    with (root / "pyproject.toml").open("a") as handle:
        handle.write(
            'also_copy = ["extra"]\n'
            'pytest_add_cli_args_test_selection = ["all"]\n'
            '[tool.coverage.run]\nomit = ["pkg/*"]\n',
        )
    snapshot = tmp_path / "missing" / "snapshot"

    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/sub/deep.py", "pkg/mod.py", "pkg/other.py"),
        tests=("pkg/mod_test.py",),
        template=_template(root, tmp_path),
    )

    for directory in (snapshot, snapshot / "mutants"):
        text = (directory / "pyproject.toml").read_text()
        assert mutable_sources(directory) == (
            "pkg/sub/deep.py",
            "pkg/mod.py",
            "pkg/other.py",
        )
        tool = from_plain(
            from_plain(tomllib.loads(text), dict[str, object])["tool"],
            dict[str, object],
        )
        mutmut = from_plain(tool["mutmut"], dict[str, object])
        run = from_plain(
            from_plain(tool["coverage"], dict[str, object])["run"],
            dict[str, object],
        )
        assert from_plain(mutmut["also_copy"], list[str]) == []
        assert from_plain(mutmut["pytest_add_cli_args_test_selection"], list[str]) == [
            "pkg/mod_test.py",
        ]
        assert from_plain(run["omit"], list[str]) == []
    assert (snapshot / "pkg/sub/deep.py").is_file()


def test_the_snapshot_finds_cp_off_the_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    template = _template(root, tmp_path)

    argvs: list[list[str]] = []

    def run(argv: list[str], *, check: bool) -> NoReturn:
        del check
        argvs.append(argv)
        raise subprocess.CalledProcessError(1, "cp")

    def which(name: str) -> None:
        del name

    monkeypatch.setattr(shutil, "which", which)
    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(subprocess.CalledProcessError):
        copy_snapshot(
            root,
            snapshot=tmp_path / "snapshot",
            sources=("pkg/mod.py",),
            tests=(),
            template=template,
        )

    assert argvs[-1][0] == "cp"


def test_a_failed_copy_stops_the_snapshot(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)

    with pytest.raises(subprocess.CalledProcessError):
        copy_snapshot(
            root,
            snapshot=tmp_path / "snapshot",
            sources=("pkg/mod.py",),
            tests=(),
            template=tmp_path / "absent",
        )


def test_snapshots_load_the_dynamo_plugin_after_the_projects_own_args(
    tmp_path: Path,
) -> None:
    root = _repo(tmp_path / "repo", body=_TWO_FUNCTIONS)
    _runnable(root)
    snapshot = tmp_path / "snapshot"

    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=("pkg/mod_test.py",),
        template=_template(root, tmp_path),
    )

    for directory in (snapshot, snapshot / "mutants"):
        settings = tomllib.loads((directory / "pyproject.toml").read_text())
        assert settings["tool"]["mutmut"]["pytest_add_cli_args"] == [
            "-o",
            "addopts=",
            "--import-mode=importlib",
            "-p",
            "codedoctor.mutation.mutmut_dynamo",
            "-p",
            "codedoctor.mutation.mutmut_param_ids",
            "-p",
            "codedoctor.mutation.mutmut_outcome",
            "-p",
            "codedoctor.mutation.mutmut_kill_guard",
            "-p",
            "no:py_pglite",
            "-p",
            "no:fast_array_utils",
            "-p",
            "no:zarr",
            "-p",
            "no:hydra_pytest",
        ]
        assert settings["tool"]["mutmut"]["mutate_only_covered_lines"] is False
        assert settings["tool"]["mutmut"]["process_isolation"] == "fork"


def test_argument_defaults_and_test_file_classification() -> None:
    """Argument defaults and test-file classification are stable."""
    parser = argparse.ArgumentParser()
    mutated._add_arguments(parser)
    assert parser.get_default("seed") == ""
    assert parser.get_default("function_sample_rate") == 1.0
    assert parser.get_default("max_functions_sampled") is None
    assert parser.get_default("workers") is None
    assert parser.get_default("paths") == [Path()]
    assert parser.get_default("emit") == "run"


def test_the_seed_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """CI seeds each PR's sample; the variable is what the workflow sets."""
    monkeypatch.setenv("PRECOMMIT_MUTATION_SEED", "178")

    flags, _ = mutated._parse_args(
        argparse.ArgumentParser(),
        argv=["--max-functions-sampled", "2", "--workers", "3"],
    )

    assert (flags.seed, flags.max_functions_sampled, flags.workers) == ("178", 2, 3)


def test_flags_parse_to_their_types_and_choices() -> None:
    flags, _ = mutated._parse_args(
        argparse.ArgumentParser(),
        argv=["--emit", "filters", "--explain", "a.py", "b.py"],
    )

    assert (flags.emit, flags.explain, flags.paths) == (
        "filters",
        True,
        [Path("a.py"), Path("b.py")],
    )
    flags, _ = mutated._parse_args(argparse.ArgumentParser(), argv=["--emit", "run"])
    assert flags.emit == "run"
    with pytest.raises(SystemExit):
        mutated._parse_args(argparse.ArgumentParser(), argv=["--emit", "RUN"])


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["--function-sample-rate", "0"], "--function-sample-rate must be in (0, 1]"),
        (["--function-sample-rate", "1.5"], "--function-sample-rate must be in (0, 1]"),
        (["--function-sample-rate", "nan"], "--function-sample-rate must be in (0, 1]"),
        (["--max-functions-sampled", "0"], "--max-functions-sampled must be positive"),
    ],
)
def test_out_of_range_sampling_flags_are_rejected(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
) -> None:
    with pytest.raises(SystemExit) as raised:
        mutated._parse_args(argparse.ArgumentParser(), argv=argv)

    assert raised.value.code == 2
    assert capsys.readouterr().err.endswith(f"error: {message}\n")


def test_the_boundary_sampling_flags_are_allowed() -> None:
    flags, _ = mutated._parse_args(
        argparse.ArgumentParser(),
        argv=["--function-sample-rate", "1", "--max-functions-sampled", "1"],
    )

    assert (flags.function_sample_rate, flags.max_functions_sampled) == (1.0, 1)


def test_sample_rejects_negative_sizes() -> None:
    with pytest.raises(ValueError, match=r"^sample size must be nonnegative$"):
        sample(("first", "second", "third"), seed="seed", size=-1)


def test_a_zero_size_samples_nothing() -> None:
    assert sample(("first",), seed="seed", size=0) == ()


@pytest.mark.parametrize("output", [None, ""])
def test_failed_mutation_graph_retains_sidecars_and_warns(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output: str | None,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg/mod_test.py").touch()
    monkeypatch.setenv("PRECOMMIT_SCOPE_MUTATION", "affected:2")
    reader_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def reader(*args: object, **kwargs: object) -> object:
        reader_calls.append((args, kwargs))
        return output

    monkeypatch.setattr(mutated, "output_argv", reader)

    assert mutated._paired_tests(root, sources=("pkg/mod.py",)) == ("pkg/mod_test.py",)
    assert len(reader_calls) == 1
    assert capsys.readouterr().err == (
        "mutation: dependency graph unavailable; using sidecars\n"
    )


@pytest.mark.parametrize("mode", ["exact", "sidecar", "affected:2"])
def test_mutation_scope_selects_sources_and_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    root = _repo(tmp_path, body=_TWO_FUNCTIONS)
    (root / "pkg/mod_test.py").touch()
    (root / "pkg/mod_extra_test.py").touch()
    monkeypatch.chdir(root)
    monkeypatch.setenv("PRECOMMIT_SCOPE", mode)
    paths = (
        ["pkg/mod.py", "pkg/mod_test.py"] if mode == "exact" else ["pkg/mod_test.py"]
    )
    monkeypatch.setattr(sys, "argv", ["mutated", *paths])
    select_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def select(*args: object, **kwargs: object) -> object:
        select_calls.append((args, kwargs))
        return (("pkg.mod.x_first__mutmut_*",), 1)

    monkeypatch.setattr(mutated, "select_functions", select)
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> object:
        run_calls.append((args, kwargs))
        return list[ShardReport]()

    monkeypatch.setattr(mutated, "_run_shards", run)
    output_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def output(*args: object, **kwargs: object) -> object:
        output_calls.append((args, kwargs))
        return "pkg/other.py\n"

    monkeypatch.setattr(mutated, "output_argv", output)

    assert mutated.main() == 0
    shard = cast(tuple[Shard, ...], run_calls[-1][1]["shards"])[0]
    assert shard.tests == (("pkg/mod_test.py",) if mode == "exact" else None)
    assert set(cast(list[str], select_calls[-1][1]["files"])) == {
        "pkg/mod.py",
        "pkg/mod_test.py",
        *(["pkg/other.py"] if mode == "affected:2" else []),
    }
    assert bool(output_calls) is (mode == "affected:2")
    if mode == "affected:2":
        argv = cast(list[str], output_calls[-1][0][0])
        assert argv[argv.index("--emit") + 1] == "files"


def test_main_handles_selection_error_and_empty_selection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Selection errors fail cleanly, while no candidates succeed."""
    monkeypatch.chdir(tmp_path)

    def unsupported(*_args: object, **_kwargs: object) -> NoReturn:
        raise ValueError("bad identifier")

    monkeypatch.setattr(mutated, "function_filters", unsupported)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])
    assert mutated.main() == 1
    assert "bad identifier" in capsys.readouterr().err

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return ()

    monkeypatch.setattr(mutated, "function_filters", function_filters)
    assert mutated.main() == 0


def test_main_reports_snapshot_preparation_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unusable snapshot fails its file, reported with the error's type."""
    _unusable_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])
    assert mutated.main() == 1
    captured = capsys.readouterr()
    assert "mutation: pkg/mod.py: OSError: no snapshot\n" in captured.err
    assert "  pkg/mod.py\n" in captured.out


def test_a_finding_always_fails_the_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _unusable_snapshot(tmp_path, monkeypatch)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])

    assert mutated.main() == 1
    out = capsys.readouterr().out
    assert "  pkg/mod.py\n" in out
    assert "advisory" not in out


def _unusable_snapshot(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Select one function of ``pkg/mod.py`` whose snapshot cannot be laid out."""
    monkeypatch.chdir(root)

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("t.py",)

    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return ("pkg.mod.x_f__mutmut_*",)

    monkeypatch.setattr(mutated, "function_filters", function_filters)
    monkeypatch.setattr(mutated, "copy_snapshot", _no_snapshot)


def _no_snapshot(*_args: object, **_kwargs: object) -> NoReturn:
    raise OSError("no snapshot")


def test_an_unparsable_paired_test_fails_its_file_in_one_line(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Mutmut never starts: one line names the file, not pytest's traceback."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "t_test.py").write_text("from m import a, b | c\n")

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("gone_test.py::test_a", "t_test.py::test_a", "t_test.py::test_b")

    monkeypatch.setattr(
        mutated,
        "_paired_tests",
        # A deleted test file ahead of the broken one must not end the scan.
        paired_tests,
    )

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return ("pkg.mod.x_f__mutmut_*",)

    monkeypatch.setattr(mutated, "function_filters", function_filters)
    snapshot_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def snapshot(*args: object, **kwargs: object) -> NoReturn:
        snapshot_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "copy_snapshot", snapshot)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])

    assert mutated.main() == 1

    assert capsys.readouterr().err == (
        "[mutated] 1/1 pkg/mod.py: FAILED\n"
        "mutation: pkg/mod.py: t_test.py:1: invalid syntax\n"
        f"mutation: FAILED: read {Path(mutated.__file__).with_name('README.md').resolve().as_uri()} before changing code or tests\n"
    )
    assert snapshot_calls == []


@pytest.mark.parametrize(
    "error",
    [OSError("disk full"), subprocess.CalledProcessError(128, "git")],
)
def test_main_fails_when_the_template_cannot_be_copied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
) -> None:
    """A disk error, or a root git cannot list, fails the run without a traceback."""
    monkeypatch.chdir(tmp_path)

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return ("pkg.mod.x_f__mutmut_*",)

    monkeypatch.setattr(mutated, "function_filters", function_filters)

    def fail(*_args: object, **_kwargs: object) -> NoReturn:
        raise error

    monkeypatch.setattr(mutated, "copy_template", fail)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])

    assert mutated.main() == 1
    assert capsys.readouterr().err == (
        f"mutation: cannot prepare the snapshot: {error}\n"
        f"mutation: FAILED: read {Path(mutated.__file__).with_name('README.md').resolve().as_uri()} before changing code or tests\n"
    )


def test_filters_skip_a_missing_file(tmp_path: Path) -> None:
    """A named path absent from disk contributes no function."""
    (tmp_path / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["pkg"]\n')
    assert function_filters(tmp_path, files=["pkg/missing.py"], sources=("pkg",)) == ()


def test_each_file_is_a_shard_and_the_biggest_go_first() -> None:
    """A long file started last would finish last, after every core idled."""
    assert plan_shards(
        {
            "one.py": ("one.x_a*",),
            "big.py": ("big.x_c*", "big.x_a*", "big.x_b*"),
            "mid.py": ("mid.x_a*", "mid.x_b*"),
            "tie.py": ("tie.x_a*",),
        },
    ) == (
        Shard(source="big.py", filters=("big.x_a*", "big.x_b*", "big.x_c*")),
        Shard(source="mid.py", filters=("mid.x_a*", "mid.x_b*")),
        Shard(source="one.py", filters=("one.x_a*",)),
        Shard(source="tie.py", filters=("tie.x_a*",)),
    )


def test_a_failing_file_does_not_stop_the_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """One file's crash costs that file; every other file still reports."""

    def mutate(root: Path, *, shard: Shard, **_: object) -> ShardReport:
        del root
        if shard.source == "pkg/bad.py":
            raise subprocess.CalledProcessError(2, ["affected.py"])
        return ShardReport(
            source=shard.source,
            outcomes={"survived": ("pkg.ok.x_f__mutmut_1",)},
        )

    monkeypatch.setattr(mutated, "_mutate", mutate)

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)

    reports = mutated._run_shards(
        tmp_path,
        shards=(
            Shard(source="pkg/bad.py", filters=("pkg.bad.x_f__mutmut_*",)),
            Shard(source="pkg/ok.py", filters=("pkg.ok.x_f__mutmut_*",)),
        ),
        children=1,
        parallel=2,
        timeout_sec=None,
    )

    by_source = {report.source: report for report in reports}
    assert by_source["pkg/ok.py"].outcomes == {"survived": ("pkg.ok.x_f__mutmut_1",)}
    assert by_source["pkg/bad.py"].failure.startswith(
        "mutation: pkg/bad.py: CalledProcessError: ",
    )
    err = capsys.readouterr().err
    assert "pkg/ok.py: 0 checked; 1 survived\n" in err
    assert "pkg/bad.py: FAILED\nmutation: pkg/bad.py: CalledProcessError" in err


def test_each_file_reports_as_it_finishes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def mutate(*_args: object, **_kwargs: object) -> object:
        return ShardReport(source="a.py", checked=4)

    monkeypatch.setattr(mutated, "_mutate", mutate)

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)

    mutated._run_shards(
        tmp_path,
        shards=(Shard(source="a.py", filters=("a.x_f*",)),),
        children=1,
        parallel=1,
        timeout_sec=None,
    )

    assert capsys.readouterr().err == "[mutated] 1/1 a.py: 4 checked\n"


def test_a_killed_runs_snapshot_is_swept_by_the_next_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    isolate_mutation_environment: Path,
) -> None:
    """A run killed mid-shard (a hook timeout) must not leak its checkout copy."""
    orphan = isolate_mutation_environment / "mutated-killed"
    (orphan / "template").mkdir(parents=True)
    orphan.with_suffix(".lock").touch()
    seen: list[str] = []

    def record(root: Path, *, snapshot: Path, **_: object) -> ShardReport:
        del root
        seen.extend(path.name for path in isolate_mutation_environment.iterdir())
        return ShardReport(source=snapshot.name)

    def copy_template(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_template", copy_template)
    monkeypatch.setattr(mutated, "_mutate", record)

    mutated._run_shards(
        tmp_path,
        shards=(Shard(source="a.py", filters=("a.x_f*",)),),
        children=1,
        parallel=1,
        timeout_sec=None,
    )

    assert "mutated-killed" not in seen
    assert len(seen) == 2
    assert list(isolate_mutation_environment.iterdir()) == []


def test_a_crash_tail_drops_spinner_frames_and_keeps_the_last_lines() -> None:
    output = "⠋ Generating\r⠙ Generating\r" + "".join(f"line {n}\n" for n in range(50))

    tail = mutated._tail(output, lines=3)

    assert tail == "line 47\nline 48\nline 49"


def test_snapshot_math_libraries_run_single_threaded() -> None:
    environ = {"PATH": "/bin", "OMP_NUM_THREADS": "64"}
    assert single_threaded_env(environ) == {
        "MKL_CBWR": "COMPATIBLE",
        "PATH": "/bin",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    assert environ == {"PATH": "/bin", "OMP_NUM_THREADS": "64"}


@pytest.mark.parametrize(
    "environ",
    [
        {"PATH": "/bin"},
        {"PATH": "/bin", "HTTPS_PROXY": "http://proxy:3128", "no_proxy": "*"},
    ],
)
def test_a_mac_sends_every_request_off_the_machine_to_a_dead_proxy(
    environ: dict[str, str],
) -> None:
    before = dict(environ)
    dead = "http://127.0.0.1:9"
    local = "localhost,127.0.0.1,::1"

    assert fork_safe_env(environ, platform="darwin") == {
        "PATH": "/bin",
        "http_proxy": dead,
        "https_proxy": dead,
        "all_proxy": dead,
        "no_proxy": local,
        "HTTP_PROXY": dead,
        "HTTPS_PROXY": dead,
        "ALL_PROXY": dead,
        "NO_PROXY": local,
    }
    assert environ == before


def test_another_platform_keeps_the_environment() -> None:
    environ = {"PATH": "/bin", "HTTPS_PROXY": "http://proxy:3128"}
    assert fork_safe_env(environ, platform="linux") == environ


def test_urllib_sends_a_remote_request_to_the_dead_proxy_and_localhost_direct(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # HTTP clients such as httpx read their proxies through urllib.
    for name in [name for name in os.environ if name.lower().endswith("_proxy")]:
        monkeypatch.delenv(name)
    for name, value in fork_safe_env({}, platform="darwin").items():
        monkeypatch.setenv(name, value)

    assert request.getproxies()["https"] == "http://127.0.0.1:9"
    assert not request.proxy_bypass("github.com")
    assert request.proxy_bypass("localhost")


def test_a_crash_tail_keeps_pytest_failure_lines_above_the_tail() -> None:
    output = (
        "E   AssertionError: boom\n"
        "FAILED pkg/mod_test.py::test_x - AssertionError: boom\n"
        "ERROR pkg/mod_test.py::test_y\n"
        "noise\n" + "".join(f"line {n}\n" for n in range(5))
    )

    tail = mutated._tail(output, lines=2)

    assert tail == (
        "E   AssertionError: boom\n"
        "FAILED pkg/mod_test.py::test_x - AssertionError: boom\n"
        "ERROR pkg/mod_test.py::test_y\n"
        "line 3\nline 4"
    )


def test_filters_are_grouped_under_the_file_they_mutate() -> None:
    assert mutated._filters_by_source(
        ("pkg.a.x_f__mutmut_*", "pkg.b.x_f__mutmut_*", "pkg.a.x_g__mutmut_*"),
        files=["pkg/a.py", "pkg/b.py", "pkg/notes.txt"],
    ) == {
        "pkg/a.py": ("pkg.a.x_f__mutmut_*", "pkg.a.x_g__mutmut_*"),
        "pkg/b.py": ("pkg.b.x_f__mutmut_*",),
    }


def test_every_finding_of_every_shard_is_printed_with_its_diff(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """No cap: a sweep needs the whole list, and the snapshot is gone after."""
    survivors = tuple(f"pkg.a.x_f__mutmut_{index}" for index in range(20))
    reports = [
        ShardReport(
            source="pkg/a.py",
            outcomes={"survived": survivors, "no tests": ("pkg.a.x_g__mutmut_1",)},
            diffs={name: f"diff of {name}" for name in survivors},
        ),
        ShardReport(
            source="pkg/b.py",
            outcomes={"unchecked": ("pkg.b.x_h__mutmut_*",)},
        ),
        ShardReport(source="pkg/c.py", failure="broken"),
    ]

    assert mutated._print_reports(reports) == 1

    out = capsys.readouterr().out
    assert out.startswith(
        "mutation: these files recorded no results; each reason is above:\n"
        "  pkg/c.py\n"
        "mutation: no test exercised these mutants, so nothing was checked:\n"
        "  pkg.a.x_g__mutmut_1\n"
        "mutation: these variants survived the selected tests:\n"
        + "".join(f"  {name}\n" for name in sorted(survivors))
        + "mutation: no mutant was checked for these selected functions:\n"
        "  pkg.b.x_h__mutmut_*\n"
        "\nCheck test coverage of these functions first.",
    )
    assert out.endswith(
        "".join(
            f"# {name}: survived\ndiff of {name}\n\n" for name in sorted(survivors)
        ),
    )


@pytest.mark.parametrize(
    ("report", "status"),
    [
        (ShardReport(source="a.py", outcomes={"survived": ()}), 0),
        (ShardReport(source="a.py", failure="x"), 1),
    ],
)
def test_a_clean_report_passes_and_a_failed_file_fails(
    report: ShardReport,
    status: int,
) -> None:
    assert mutated._print_reports([report]) == status


def test_a_mutmut_run_past_its_limit_is_stopped_with_what_it_started(
    tmp_path: Path,
) -> None:
    """A hung run would otherwise hold the hook, and its workers, forever."""
    job = tmp_path / "job.pid"
    script = f"sleep 60 & echo $! > {job}; wait"

    with pytest.raises(subprocess.TimeoutExpired):
        mutated._run_mutmut(
            ["/bin/sh", "-c", script],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout_sec=0.05,
        )

    # Not this process's child, so once killed it is gone when its parent reaps it.
    pid = int(job.read_text())
    for _ in range(300):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.01)  # house-ignore[sleep] -- Not our child: no exit event.
    else:
        pytest.fail(f"the job {pid} outlived its run's limit")


def test_a_mutmut_run_without_a_limit_returns_what_it_printed(tmp_path: Path) -> None:
    done = mutated._run_mutmut(
        ["/bin/sh", "-c", "echo out; echo err >&2; exit 3"],
        cwd=tmp_path,
        env=dict(os.environ),
        timeout_sec=None,
    )
    assert (done.returncode, done.stdout, done.stderr) == (3, "out\n", "err\n")


def test_a_shard_past_its_limit_is_reported_and_costs_no_other(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def hangs(argv: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        del options
        raise subprocess.TimeoutExpired(argv, 900.0)

    monkeypatch.setattr(mutated, "_run_mutmut", hangs)

    def copy_snapshot(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_snapshot", copy_snapshot)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("t.py",)

    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)

    report = run_shard(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=1,
        timeout_sec=900.0,
    )

    assert report == ShardReport(
        source="pkg/mod.py",
        failure="mutation: pkg/mod.py: mutmut ran past its 900 s limit",
    )


def test_mutmut_retries_segfaulted_and_unrun_mutants_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    filters = ("pkg.mod.x_f__mutmut_*",)
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> object:
        run_calls.append((args, kwargs))
        return subprocess.CompletedProcess([], 0, "", "")

    load_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def load(*args: object, **kwargs: object) -> object:
        load_calls.append((args, kwargs))
        return None

    data = SimpleNamespace(
        load=load,
        exit_code_by_key={
            "pkg.mod.x_f__mutmut_1": -11,
            "pkg.mod.x_f__mutmut_2": None,
            "pkg.mod.x_f__mutmut_3": 1,
            "pkg.mod.x_other__mutmut_1": -11,
        },
    )
    loaded_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def loaded(*args: object, **kwargs: object) -> object:
        loaded_calls.append((args, kwargs))
        return data

    monkeypatch.setattr(mutated, "_run_mutmut", run)

    def copy_snapshot(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_snapshot", copy_snapshot)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("t.py",)

    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)
    monkeypatch.setitem(mutated.__dict__, "SourceFileMutationData", loaded)

    def collect(*_args: object, **_kwargs: object) -> object:
        return ShardReport(source="pkg/mod.py")

    monkeypatch.setattr(mutated, "_collect", collect)

    mutated._mutate(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=filters),
        snapshot=snapshot,
        template=tmp_path,
        workers=4,
        timeout_sec=7.0,
    )

    assert len(run_calls) == 2
    single = {
        **fork_safe_env(single_threaded_env(os.environ)),
        "TMPDIR": str(snapshot.parent / "tmp"),
    }
    assert [call[1]["env"] for call in run_calls] == [single, single]
    assert (snapshot.parent / "tmp").is_dir()
    assert [call[1]["timeout_sec"] for call in run_calls] == [7.0, 7.0]
    assert run_calls[1][0][0] == [
        sys.executable,
        "-m",
        "codedoctor.mutation.mutmut_cli",
        "run",
        "--max-children",
        "1",
        "pkg.mod.x_f__mutmut_1",
        "pkg.mod.x_f__mutmut_2",
    ]
    assert run_calls[1][1] == {"cwd": snapshot, "env": single, "timeout_sec": 7.0}
    assert loaded_calls == [((), {"path": snapshot / "mutants" / "pkg/mod.py"})]
    assert load_calls == [((), {})]


def test_a_retry_past_its_limit_keeps_what_the_first_run_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The mutants it retried stay inconclusive; every other result stands."""
    argvs: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        if len(argvs) == 1:
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise subprocess.TimeoutExpired(argv, 7.0)

    data = SimpleNamespace(
        load=lambda: None,
        exit_code_by_key={"pkg.mod.x_f__mutmut_1": None},
    )
    collected = ShardReport(source="pkg/mod.py", checked=3)
    monkeypatch.setattr(mutated, "_run_mutmut", run)

    def copy_snapshot(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_snapshot", copy_snapshot)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("t.py",)

    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)

    def load_data(*_args: object, **_kwargs: object) -> object:
        return data

    monkeypatch.setitem(mutated.__dict__, "SourceFileMutationData", load_data)

    def collect(*_args: object, **_kwargs: object) -> object:
        return collected

    monkeypatch.setattr(mutated, "_collect", collect)

    report = run_shard(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=1,
        timeout_sec=7.0,
    )

    assert report == collected
    assert len(argvs) == 2


def test_a_mutmut_crash_reports_the_tail_of_its_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout = "".join(f"out {n}\n" for n in range(60))
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> object:
        run_calls.append((args, kwargs))
        return subprocess.CompletedProcess([], 3, stdout, "err\n")

    monkeypatch.setattr(mutated, "_run_mutmut", run)

    def copy_snapshot(*_args: object, **_kwargs: object) -> object:
        return None

    monkeypatch.setattr(mutated, "copy_snapshot", copy_snapshot)

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("t.py",)

    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)

    report = run_shard(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=5,
        timeout_sec=None,
    )

    assert report.source == "pkg/mod.py"
    assert report.failure == (
        "".join(f"out {n}\n" for n in range(21, 60))
        + "err\nmutation: pkg/mod.py: mutmut exited 3 before recording results; "
        "its output is above."
    )
    argv = cast("list[str]", run_calls[-1][0][0])
    assert argv[:6] == [
        sys.executable,
        "-m",
        "codedoctor.mutation.mutmut_cli",
        "run",
        "--max-children",
        "5",
    ]
    assert run_calls[-1][1] == {
        "cwd": tmp_path / "snapshot",
        "env": {
            **fork_safe_env(single_threaded_env(os.environ)),
            "TMPDIR": str(tmp_path / "tmp"),
        },
        "timeout_sec": None,
    }


def test_a_shard_s_named_tests_replace_its_paired_tests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A negative scope names the tests; pairing must not swap them out."""
    copied: list[object] = []

    def copy_snapshot(*_args: object, **kwargs: object) -> None:
        copied.append(kwargs["tests"])

    def paired_tests(*_args: object, **_kwargs: object) -> object:
        return ("pkg/mod_test.py",)

    def run(*_args: object, **_kwargs: object) -> object:
        return subprocess.CompletedProcess([], 3, "", "")

    monkeypatch.setattr(mutated, "copy_snapshot", copy_snapshot)
    monkeypatch.setattr(mutated, "_paired_tests", paired_tests)
    monkeypatch.setattr(mutated, "_run_mutmut", run)

    mutated._mutate(
        tmp_path,
        shard=Shard(
            source="pkg/mod.py",
            filters=("pkg.mod.x_f__mutmut_*",),
            tests=("pkg/named_test.py",),
        ),
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=1,
        timeout_sec=None,
    )

    assert copied == [("pkg/named_test.py",)]


def test_the_snapshot_mutates_only_the_selected_functions(tmp_path: Path) -> None:
    """Every unselected function is pragma-skipped; line numbers are unchanged."""
    body = (
        "def first(value):  # noqa: ANN001 -- kept.\n"
        "    return value + 1\n"
        "\n\n"
        "class Holder:\n"
        "    def other(self):\n"
        "        return 3\n"
        "\n"
        "    def method(self):  \n"
        "        return 2\n"
        "\n\n"
        "def second(value):\n"
        "    return value * 2\n"
        "\n\n"
        "def third(\n"
        "    value,\n"
        "):\n"
        "    # A comment between header and body.\n"
        "\n"
        "    return value - 1\n"
    )
    root = _repo(tmp_path / "repo", body=body)
    snapshot = tmp_path / "snapshot"

    copy_snapshot(
        root,
        template=_template(root, tmp_path),
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=("pkg/mod_test.py",),
        filters=(
            "pkg.mod.x_second__mutmut_*",
            f"pkg.mod.x{CLASS_NAME_SEPARATOR}Holder{CLASS_NAME_SEPARATOR}other__mutmut_*",
        ),
    )

    lines = (snapshot / "pkg/mod.py").read_text().splitlines()
    assert len(lines) == len(body.splitlines())
    skip = "# pragma: no mutate block"
    assert lines[0] == f"def first(value):  {skip} # noqa: ANN001 -- kept."
    assert lines[5] == "    def other(self):"
    assert lines[8] == f"    def method(self):    {skip}"
    assert lines[12] == "def second(value):"
    assert lines[16:19] == ["def third(", "    value,", f"):  {skip}"]
    module, mutations, _, ignored = create_mutations(
        filename="pkg/mod.py",
        code="\n".join(lines) + "\n",
    )
    del module
    assert ignored == {"first", "method", "third"}
    owners = {m.contained_by_top_level_function for m in mutations}
    assert {owner.name.value for owner in owners if owner is not None} == {
        "other",
        "second",
    }
    assert None not in owners


@pytest.mark.parametrize("mode", ["", " block"])
def test_snapshot_selection_precedes_selective_header_explanations(
    tmp_path: Path,
    mode: str,
) -> None:
    comment = f"# pragma: no mutate[case-insensitive]{mode} -- Explanation."
    root = _repo(
        tmp_path / "repo",
        body=(
            f"def unselected():  {comment}\n    return 1\n\n"
            "def selected():\n    return 2\n"
        ),
    )
    snapshot = tmp_path / "snapshot"
    copy_snapshot(
        root,
        template=_template(root, tmp_path),
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=(),
        filters=("pkg.mod.x_selected__mutmut_*",),
    )
    source = (snapshot / "pkg/mod.py").read_text()
    generated = mutmut_adapter.mutate_file_contents("pkg/mod.py", source)
    assert generated.mutant_names
    assert all(
        name.startswith("x_selected__mutmut_") for name in generated.mutant_names
    )
    assert comment in source
    assert "# pragma: no mutate block" in source.partition("--")[0]


def test_the_skip_pragma_keeps_each_line_ending(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/mod.py").write_bytes(
        b"def first(X):\r\n    return 1\r\ndef second():\n    return 2\n",
    )
    (root / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["pkg"]\n')
    snapshot = tmp_path / "snapshot"

    copy_snapshot(
        root,
        template=_template(root, tmp_path),
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=(),
        filters=("pkg.mod.x_second__mutmut_*",),
    )

    assert (snapshot / "pkg/mod.py").read_bytes() == (
        b"def first(X):  # pragma: no mutate block\r\n    return 1\r\n"
        b"def second():\n    return 2\n"
    )


def test_the_skip_pragma_counts_only_python_line_breaks(tmp_path: Path) -> None:
    """``str.splitlines`` also breaks at U+2028; Python's tokenizer does not."""
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg/mod.py").write_bytes(
        'S = "x\u2028y\x0cz"\ndef a():\n    return S\ndef b():\n    return 2\n'.encode(),
    )
    (root / "pyproject.toml").write_text('[tool.mutmut]\nsource_paths = ["pkg"]\n')
    snapshot = tmp_path / "snapshot"

    copy_snapshot(
        root,
        template=_template(root, tmp_path),
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=(),
        filters=("pkg.mod.x_b__mutmut_*",),
    )

    assert (snapshot / "pkg/mod.py").read_bytes().decode() == (
        'S = "x\u2028y\x0cz"\ndef a():  # pragma: no mutate block\n'
        "    return S\ndef b():\n    return 2\n"
    )


def test_parsing_never_sizes_the_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every gate passes ``--workers``; probing the machine for a default is waste."""
    sized: list[int] = []
    monkeypatch.setattr(mutated, "default_workers", lambda: sized.append(1) or 1)
    parser = argparse.ArgumentParser()
    mutated._add_arguments(parser)

    parser.parse_args(["--workers", "2"])

    assert sized == []


def _recorded_results(snapshot: Path, *, indexed: bool) -> None:
    """Write real mutmut metadata and generated functions into a test snapshot."""
    original = snapshot / "pkg/mod.py"
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_text(
        "class Builder:\n"
        "    def g(self):\n        size = len(self.rows)\n"
        "        return np.arange(size, dtype=np.int64)\n",
    )
    path = snapshot / "mutants/pkg/mod.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "def x_f__mutmut_orig():\n    return cast(int, value)\n\n"
        "def x_f__mutmut_1():\n    return cast(None, value)\n\n"
        "def x_f__mutmut_2():\n    return cast(int, value) + 1\n\n"
        "def x_g__mutmut_orig(self):\n    size = len(self.rows)\n"
        "    return np.arange(size, dtype=np.int64)\n\n"
        "def x_g__mutmut_1(self):\n    size = len(self.rows)\n"
        "    return np.arange(size)\n\n"
        "def x_other__mutmut_orig():\n    return 1\n\n"
        "def x_other__mutmut_1():\n    return 2\n",
    )
    data = SourceFileMutationData(path=path)
    data.exit_code_by_key = {
        "pkg.mod.x_f__mutmut_1": 0,
        "pkg.mod.x_f__mutmut_2": 0,
        "pkg.mod.x_f__mutmut_3": 1,
        "pkg.mod.x_f__mutmut_4": None,
        "pkg.mod.x_f__mutmut_5": 33,
        "pkg.mod.x_g__mutmut_1": 0,
        "pkg.mod.x_other__mutmut_1": 0,
    }
    data.save()
    if indexed:
        functions = ast.parse(path.read_text()).body
        MutantLineSpans(
            path=path,
            span_by_function_name={
                node.name: LineSpan(node.lineno, node.end_lineno or node.lineno)
                for node in functions
                if isinstance(node, ast.FunctionDef)
            },
        ).save()


@pytest.mark.parametrize("indexed", [False, True])
def test_collected_results_filter_equivalents_and_preserve_other_outcomes(
    tmp_path: Path,
    *,
    indexed: bool,
) -> None:
    _recorded_results(tmp_path, indexed=indexed)
    shard = Shard(
        source="pkg/mod.py",
        filters=(
            "pkg.mod.x_f__mutmut_*",
            "pkg.mod.x_g__mutmut_*",
            "pkg.mod.x_h__mutmut_*",
        ),
    )
    report = mutated._collect(tmp_path, shard=shard)
    assert report == ShardReport(
        source="pkg/mod.py",
        outcomes={
            "survived": ("pkg.mod.x_f__mutmut_2",),
            "no tests": ("pkg.mod.x_f__mutmut_5",),
            "inconclusive": ("pkg.mod.x_f__mutmut_4 (not checked, exit None)",),
            "unchecked": ("pkg.mod.x_h__mutmut_*",),
        },
        diffs={
            "pkg.mod.x_f__mutmut_2": "--- pkg/mod.py\n+++ pkg/mod.py\n@@ -1,2 +1,2 @@\n"
            " def f():\n-    return cast(int, value)\n"
            "+    return cast(int, value) + 1",
        },
        checked=5,
    )
    source = tmp_path / "pkg/mod.py"
    source.write_text("len = float\n" + source.read_text())
    assert mutated._collect(tmp_path, shard=shard).outcomes["survived"] == (
        "pkg.mod.x_f__mutmut_2",
        "pkg.mod.x_g__mutmut_1",
    )


@pytest.mark.parametrize("rule", ["diagnostic-text", "case-insensitive"])
def test_legacy_comments_cannot_accept_surviving_mutants(
    tmp_path: Path,
    rule: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = (
        'def f():\n    raise ValueError("Bad input")  '
        f"# mutmut: accept[{rule}] -- Display only.\n"
    )
    root = _repo(tmp_path, body=source)
    generated = mutate_file_contents("pkg/mod.py", source)
    path = root / "mutants/pkg/mod.py"
    path.parent.mkdir(parents=True)
    path.write_text(generated.code)
    data = SourceFileMutationData(path=path)
    data.exit_code_by_key = {
        f"pkg.mod.{name}": (
            0
            if any(
                text in mutated._functions(f"pkg.mod.{name}", path=path)[1]
                for text in ('"bad input"', '"BAD INPUT"')
            )
            else 1
        )
        for name in generated.mutant_names
    }
    data.save()
    recorded = path.with_suffix(".py.meta").read_bytes()

    report = mutated._collect(
        root,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
    )

    assert report.checked == len(data.exit_code_by_key)
    assert len(report.outcomes["survived"]) == 2
    assert path.with_suffix(".py.meta").read_bytes() == recorded
    assert mutated._print_reports([report]) == 1
    output = capsys.readouterr().out
    assert "accepted" not in output
    assert '+    raise ValueError("bad input")' in output
    assert '+    raise ValueError("BAD INPUT")' in output


def test_exact_collection_counts_only_requested_ids(tmp_path: Path) -> None:
    _recorded_results(tmp_path, indexed=True)
    data = SourceFileMutationData(path=tmp_path / "mutants/pkg/mod.py")
    data.load()
    data.exit_code_by_key["pkg.mod.x_f__mutmut_10"] = 1
    data.exit_code_by_key["pkg.mod.x_f__mutmut_100"] = None
    data.save()

    report = mutated._collect(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_1",)),
    )

    assert report.checked == 1
    assert not any(report.outcomes.values())


def test_exact_retry_does_not_execute_longer_numeric_suffixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recorded_results(tmp_path, indexed=True)
    data = SourceFileMutationData(path=tmp_path / "mutants/pkg/mod.py")
    data.load()
    data.exit_code_by_key = {
        "pkg.mod.x_f__mutmut_1": None,
        "pkg.mod.x_f__mutmut_10": -11,
        "pkg.mod.x_f__mutmut_100": None,
    }
    data.save()
    argvs: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(mutated, "_run_mutmut", run)

    mutated._retry_inconclusive(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_1",)),
        timeout_sec=7.0,
    )

    (argv,) = argvs
    assert argv == [
        sys.executable,
        "-m",
        "codedoctor.mutation.mutmut_cli",
        "run",
        "--max-children",
        "1",
        "pkg.mod.x_f__mutmut_1",
    ]


@pytest.mark.parametrize("indexed", [False, True])
def test_generated_function_sources_and_diffs_are_read_in_order(
    tmp_path: Path,
    *,
    indexed: bool,
) -> None:
    _recorded_results(tmp_path, indexed=indexed)
    name = "pkg.mod.x_f__mutmut_2"
    original, mutant = mutated._functions(name, path=tmp_path / "mutants/pkg/mod.py")
    assert original.strip() == "def f():\n    return cast(int, value)"
    assert mutant.strip() == "def f():\n    return cast(int, value) + 1"
    assert mutated._diff(tmp_path, name=name, source="pkg/mod.py") == (
        "--- pkg/mod.py\n+++ pkg/mod.py\n@@ -1,2 +1,2 @@\n"
        " def f():\n-    return cast(int, value)\n+    return cast(int, value) + 1"
    )


def test_template_copy_uses_the_listing_and_preserves_bytes_and_links(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path / "repo", body="value = 'café'\n")
    (root / "pkg/link.py").symlink_to("mod.py")
    (root / ".hidden").write_bytes(b"\x00\xff")
    (root / "ignored").write_text("not listed")
    listing_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def listing(*args: object, **kwargs: object) -> object:
        listing_calls.append((args, kwargs))
        return subprocess.CompletedProcess(
            [],
            0,
            "missing\0pkg/mod.py\0pkg/link.py\0.hidden\0",
            "",
        )

    monkeypatch.setattr(subprocess, "run", listing)
    template = tmp_path / "template"
    mutated.copy_template(root, template=template)
    assert listing_calls == [
        (
            (["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],),
            {"cwd": root, "stdout": subprocess.PIPE, "check": True, "text": True},
        ),
    ]
    assert (template / "pkg/mod.py").read_bytes() == (root / "pkg/mod.py").read_bytes()
    assert (template / "pkg/link.py").is_symlink()
    assert (template / "pkg/link.py").readlink() == Path("mod.py")
    assert (template / ".hidden").read_bytes() == b"\x00\xff"
    assert not (template / "missing").exists()
    assert not (template / "ignored").exists()


def test_shard_runs_real_snapshot_and_collection_around_the_process_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(
        tmp_path / "repo",
        body="def f():\n    return 1\n\ndef other():\n    return 2\n",
    )
    _runnable(root)
    (root / "pkg/mod_test.py").write_text("def test_f():\n    pass\n")
    snapshot = tmp_path / "snapshot"
    template = _template(root, tmp_path)
    shard = Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",))
    runs: list[tuple[list[str], Path, dict[str, str], float | None]] = []

    def run(
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_sec: float | None,
    ) -> subprocess.CompletedProcess[str]:
        runs.append((argv, cwd, env, timeout_sec))
        return _finish_recorded_run(argv, cwd=cwd, env=env, timeout_sec=timeout_sec)

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    report = run_shard(
        root,
        shard=shard,
        snapshot=snapshot,
        template=template,
        workers=3,
        timeout_sec=7.0,
    )
    assert report.source == "pkg/mod.py"
    assert report.failure == ""
    assert report.checked == 4
    assert report.outcomes["survived"] == ("pkg.mod.x_f__mutmut_2",)
    assert report.diffs["pkg.mod.x_f__mutmut_2"].startswith("--- pkg/mod.py\n")
    assert not snapshot.exists()
    first, _ = runs
    assert first == (
        [
            sys.executable,
            "-m",
            "codedoctor.mutation.mutmut_cli",
            "run",
            "--max-children",
            "3",
            "pkg.mod.x_f__mutmut_*",
            "pkg.mod.x_f__mutmut_1",
        ],
        snapshot,
        {
            **fork_safe_env(single_threaded_env(os.environ)),
            "TMPDIR": str(tmp_path / "tmp"),
        },
        7.0,
    )


def _finish_recorded_run(
    argv: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float | None,
) -> subprocess.CompletedProcess[str]:
    """Stand in for mutmut's process, writing its real on-disk output."""
    del env, timeout_sec
    settings = from_plain(
        tomllib.loads((cwd / "pyproject.toml").read_text()),
        dict[str, dict[str, dict[str, object]]],
    )["tool"]["mutmut"]
    assert settings["source_paths"] == ["pkg/mod.py"]
    assert settings["pytest_add_cli_args_test_selection"] == ["pkg/mod_test.py"]
    assert (cwd / "mutants/pkg/mod_test.py").is_file()
    if "pkg.mod.x_f__mutmut_*" in argv:
        assert (cwd / "pkg/mod.py").read_text() == (
            "def f():\n    return 1\n\n"
            "def other():  # pragma: no mutate block\n    return 2\n"
        )
    _recorded_results(cwd, indexed=True)
    return subprocess.CompletedProcess(argv, 0, "", "")


def test_no_paired_tests_preserves_the_source_and_failure(tmp_path: Path) -> None:
    root = _repo(tmp_path / "repo", body="def f():\n    return 1\n")
    shard = Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",))
    assert run_shard(
        root,
        shard=shard,
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=1,
        timeout_sec=None,
    ) == ShardReport(
        source="pkg/mod.py",
        failure="mutation: pkg/mod.py: no paired tests found",
    )


def test_shards_share_one_real_template_and_remove_their_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = _repo(tmp_path / "repo", body="def f():\n    return 1\n")
    listings: list[list[str]] = []

    def listing(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        listings.append(argv)
        return subprocess.CompletedProcess(argv, 0, "pkg/mod.py\0", "")

    monkeypatch.setattr(subprocess, "run", listing)
    seen: list[tuple[Path, Path, Path, int, float | None]] = []
    monkeypatch.setattr(mutated, "_mutate", partial(_inspect_shard_template, seen=seen))
    shards = tuple(Shard(source=f"{n}.py", filters=(f"{n}.x_f*",)) for n in "ab")
    reports = mutated._run_shards(
        root,
        shards=shards,
        children=2,
        parallel=1,
        timeout_sec=3.0,
    )
    assert len(reports) == 2
    assert len(listings) == 1
    assert len(seen) == 2
    assert {item[0] for item in seen} == {root}
    assert len({item[1] for item in seen}) == 2
    assert len({item[2] for item in seen}) == 1
    assert {item[3] for item in seen} == {2}
    assert {item[4] for item in seen} == {3.0}
    assert all(not item[1].exists() and not item[2].exists() for item in seen)


def _inspect_shard_template(
    root: Path,
    *,
    shard: Shard,
    snapshot: Path,
    template: Path,
    workers: int,
    timeout_sec: float | None,
    seen: list[tuple[Path, Path, Path, int, float | None]],
) -> ShardReport:
    """Observe the real template from inside each shard's lifetime."""
    assert (template / "pkg/mod.py").read_bytes() == (root / "pkg/mod.py").read_bytes()
    snapshot.mkdir()
    (snapshot / "data").write_text("temporary")
    seen.append((root, snapshot, template, workers, timeout_sec))
    return ShardReport(source=shard.source)


@pytest.mark.parametrize("seed", ["alpha", "beta", "gamma"])
def test_uncapped_selection_passes_the_seed_and_restores_configuration(
    tmp_path: Path,
    seed: str,
) -> None:
    root = _repo(tmp_path, body=_MANY)
    before = configuration.config()
    full = function_filters(root, files=["pkg/mod.py"], sources=("pkg",))
    assert mutated.select_functions(
        root,
        files=["pkg/mod.py"],
        sources=("pkg",),
        seed=seed,
        rate=0.25,
        most=None,
    ) == (sample(full, seed=seed, size=3), len(full))
    assert configuration.config() is before


@pytest.mark.parametrize("fails", [False, True])
def test_capped_selection_restores_configuration_even_after_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    fails: bool,
) -> None:
    root = _repo(tmp_path, body=_MANY)
    before = configuration.config()
    if fails:
        monkeypatch.setattr(mutated, "_declared", _unparsable)
        with pytest.raises(ValueError, match=r"^parse$"):
            mutated.select_functions(
                root,
                files=["pkg/mod.py"],
                sources=("pkg",),
                seed="",
                rate=1,
                most=1,
            )
    else:
        assert mutated.select_functions(
            root,
            files=["pkg/mod.py"],
            sources=("pkg",),
            seed="",
            rate=1,
            most=1,
        )[0]
    assert configuration.config() is before


def _unparsable(*_args: object, **_kwargs: object) -> NoReturn:
    raise ValueError("parse")


def test_shard_priority_is_count_then_source_not_insertion_or_filter_order() -> None:
    assert plan_shards({"a.py": ("z",), "z.py": ("a", "b"), "b.py": ("a",)}) == (
        Shard(source="z.py", filters=("a", "b")),
        Shard(source="a.py", filters=("z",)),
        Shard(source="b.py", filters=("a",)),
    )


@pytest.mark.parametrize(
    ("source", "raises"),
    [
        ('(x or "").split(",")[1]', True),
        ('(x or "a,b").split(",")[-2]', False),
        ('(x or "a,b").split(",")[2]', True),
        ('(x or "a,b").split(",", 0)[1]', True),
        ('(x or "a,b,").split(",", 1)[1]', False),
        ('(x or ",a,b").split(",", 1)[-2]', False),
        ('(x or "a,b").split(",")[1]', False),
    ],
)
def test_raising_fallback_respects_separator_maxsplit_and_index_bounds(
    source: str,
    *,
    raises: bool,
) -> None:
    node = ast.parse(source, mode="eval").body
    assert isinstance(node, ast.Subscript)
    fallback = mutated._raising_fallback(node)
    assert (fallback is not None) is raises
    if raises:
        assert isinstance(node.value, ast.Call)
        assert isinstance(node.value.func, ast.Attribute)
        assert fallback is node.value.func.value


@pytest.mark.parametrize("value", ["headers[name]", "headers[1]"])
def test_header_normalization_preserves_non_string_keys(value: str) -> None:
    node = ast.parse(value, mode="eval").body
    assert isinstance(node, ast.Subscript)
    assert mutated._lowered(node.slice) is node.slice


@pytest.mark.parametrize("frame", list("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"))
def test_crash_tail_removes_indented_spinners_and_preserves_x(frame: str) -> None:
    output = f"\r  {frame} spinning\r\n\t\nX details\nFAILED test_x\n"
    assert mutated._tail(output, lines=10) == "X details\nFAILED test_x"


def test_mixed_case_proxy_variables_cannot_bypass_the_dead_proxy() -> None:
    assert fork_safe_env(
        {
            "HtTp_PrOxY": "http://live:3128",
            "ftp_proxy": "http://live:3128",
            "PATH": "/bin",
        },
        platform="darwin",
    ) == fork_safe_env({"PATH": "/bin"}, platform="darwin")


def test_process_runs_in_the_requested_directory_with_only_its_environment(
    tmp_path: Path,
) -> None:
    child = tmp_path / "child"
    child.mkdir()
    argv = ["/bin/sh", "-c", 'pwd; echo "$MUTATION_TEST_VALUE"; echo err >&2; exit 3']
    result = mutated._run_mutmut(
        argv,
        cwd=child,
        env={"MUTATION_TEST_VALUE": "isolated"},
        timeout_sec=None,
    )
    assert cast(list[str], result.args) == argv
    assert result.returncode == 3
    assert result.stdout == f"{child}\nisolated\n"
    assert result.stderr == "err\n"


@pytest.mark.parametrize("already_gone", [False, True])
def test_timed_out_process_is_drained_even_if_its_group_already_exited(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    already_gone: bool,
) -> None:
    expired = subprocess.TimeoutExpired(["job"], 0.1)
    process = _TimedOutProcess(expired)
    popen_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def popen(*args: object, **kwargs: object) -> object:
        popen_calls.append((args, kwargs))
        return process

    killed: list[tuple[int, int]] = []

    def killpg(pid: int, sig: int) -> None:
        killed.append((pid, sig))
        if already_gone:
            raise ProcessLookupError

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    with pytest.raises(subprocess.TimeoutExpired) as raised:
        mutated._run_mutmut(["job"], cwd=tmp_path, env={}, timeout_sec=0.1)
    assert raised.value is expired
    assert killed == [(123, signal.SIGKILL)]
    assert process.timeouts == [0.1, None]
    assert popen_calls == [
        (
            (["job"],),
            {
                "cwd": tmp_path,
                "env": {},
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "start_new_session": True,
            },
        ),
    ]


class _TimedOutProcess:
    """Stands in for a ``Popen`` whose first wait expires and second drains."""

    pid = 123
    returncode = -9

    def __init__(self, expired: subprocess.TimeoutExpired) -> None:
        self.expired = expired
        self.timeouts: list[float | None] = []

    def communicate(self, timeout: float | None = None) -> tuple[str, str]:
        """Expire on the first wait; drain on the second."""
        self.timeouts.append(timeout)
        if len(self.timeouts) == 1:
            raise self.expired
        return ("tail", "err")

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> bool:
        return False


def test_report_includes_all_failed_files_and_the_full_attention_message(
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports = [
        ShardReport(source="b.py", failure="b"),
        ShardReport(source="a.py", failure="a"),
        ShardReport(
            source="c.py",
            outcomes={"no tests": ("no_tests",), "inconclusive": ("unknown",)},
        ),
    ]
    assert mutated._print_reports(reports) == 1
    assert capsys.readouterr().out == (
        "mutation: these files recorded no results; each reason is above:\n"
        "  a.py\n  b.py\n"
        "mutation: no test exercised these mutants, so nothing was checked:\n"
        "  no_tests\nmutation: these mutants have inconclusive results:\n  unknown\n"
        "\nCheck test coverage of these functions first. Missing test "
        "selection or sandbox imports can also prevent coverage.\n"
    )


def test_progress_separates_multiple_outcome_counts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    mutated._progress(
        ShardReport(
            source="mod.py",
            checked=5,
            outcomes={"no tests": ("a", "b"), "survived": ("c",)},
        ),
        done=2,
        total=3,
    )
    assert capsys.readouterr().err == (
        "[mutated] 2/3 mod.py: 5 checked; 2 no tests, 1 survived\n"
    )


def test_main_prefers_changed_functions_from_the_requested_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _changed_repo(tmp_path)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "mutated",
            "--emit",
            "filters",
            "--prefer-changed",
            "HEAD",
            "--max-functions-sampled",
            "1",
            "--workers",
            "1",
            "pkg/mod.py",
        ],
    )
    assert mutated.main() == 0
    assert capsys.readouterr().out == "pkg.mod.x_f7__mutmut_*\n"


@pytest.mark.parametrize("command", ["diff", "ls-files"])
def test_change_selection_checks_each_subprocess_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    command: str,
) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        partial(_failing_git_command, command=command),
    )
    with pytest.raises(subprocess.CalledProcessError) as raised:
        mutated.changed_functions(tmp_path, base="BASE", files=["mod.py"])
    assert raised.value.returncode == 128
    assert cast(list[str], raised.value.cmd)[1] == command


def _failing_git_command(
    argv: list[str],
    *,
    command: str,
    check: bool = False,
    **options: object,
) -> subprocess.CompletedProcess[str]:
    """Emulate subprocess.run's check behavior without requiring git."""
    del options
    if argv[1] == command and check:
        raise subprocess.CalledProcessError(128, argv)
    return subprocess.CompletedProcess(argv, 128 if argv[1] == command else 0, "", "")


def test_changed_functions_parses_multiple_line_hunks_deletions_and_untracked_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "mod.py").write_text(
        "def first():\n    return 1\n\ndef second():\n    return 2\n",
    )
    (tmp_path / "new.py").write_text("def inline(): return 3\n")
    (tmp_path / "last.py").write_text("def last(): return 4\n")
    (tmp_path / "XXXX").write_text("def unrelated(): return 5\n")
    (tmp_path / "+++ /dev").mkdir(parents=True)
    (tmp_path / "+++ /dev/null").write_text("def unrelated(): return 6\n")
    answers = [
        subprocess.CompletedProcess(
            [],
            0,
            "+++ b/mod.py\n@@ -1,2 +1,2 @@\n@@ -5 +5,0 @@\n"
            "+++ /dev/null\n@@ -1 +1 @@\n+++ b/last.py\n@@ -1 +1 @@\n",
            "",
        ),
        subprocess.CompletedProcess([], 0, "mod.py last.py", ""),
    ]

    argvs: list[list[str]] = []

    def run(argv: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        return answers.pop(0)

    monkeypatch.setattr(subprocess, "run", run)
    assert mutated.changed_functions(
        tmp_path,
        base="BASE",
        files=["mod.py", "new.py", "last.py", "notes.txt"],
    ) == {
        "mod.x_first__mutmut_*",
        "mod.x_second__mutmut_*",
        "new.x_inline__mutmut_*",
        "last.x_last__mutmut_*",
    }
    assert argvs[1] == ["git", "ls-files", "--", "mod.py", "new.py", "last.py"]


def test_unsupported_bare_identifier_message_has_no_empty_class_prefix(
    tmp_path: Path,
) -> None:
    path = tmp_path / "mod.py"
    path.write_text("def K():\n    return 1\n")
    with pytest.raises(
        ValueError,
        match="mutmut does not support identifier",
    ) as raised:
        _functions_in(path)
    assert str(raised.value) == f"{path}: mutmut does not support identifier 'K'"


@pytest.mark.parametrize(
    ("count", "rate", "most", "checks", "size"),
    [(4, 0.5, 3, 4, 2), (6, 0.5, 3, 5, 3), (3, 1.0, 1, 1, 1)],
)
def test_capped_selection_checks_only_until_the_rate_can_fill_the_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    count: int,
    rate: float,
    most: int,
    checks: int,
    size: int,
) -> None:
    root = _repo(tmp_path, body="")
    files = [f"pkg/m{n}.py" for n in range(count)]
    known = {f"pkg/m{n}.py": (f"pkg.m{n}.x_f__mutmut_*",) for n in range(count)}
    for name in files:
        (root / name).write_text(
            "def f(x):\n    return x + 1\n\ndef stub():\n    ...\n",
        )

    def file_filters(path: str, *, root: Path) -> tuple[str, ...]:
        del root
        return known[path]

    monkeypatch.setattr(mutated, "_file_filters", file_filters)
    full = function_filters(root, files=files, sources=("pkg",))
    checked: list[tuple[list[str], int]] = []
    real = mutated.function_filters

    def check(
        root: Path,
        *,
        files: list[str],
        sources: tuple[str, ...],
        workers: int = 1,
    ) -> tuple[str, ...]:
        checked.append((files, workers))
        return real(root, files=files, sources=sources, workers=workers)

    monkeypatch.setattr(mutated, "function_filters", check)
    selected, _ = mutated.select_functions(
        root,
        files=files,
        sources=("pkg",),
        seed="",
        rate=rate,
        most=most,
        preferred=frozenset(full),
    )
    assert selected == sample(full, seed="", size=size)
    assert len(checked) == checks
    assert all(workers == 1 for _, workers in checked)
    assert all(len(files) == 1 for files, _ in checked)


def test_multiple_broken_sidecars_are_reported_on_separate_lines(
    tmp_path: Path,
) -> None:
    root = _repo(tmp_path, body="def f():\n    return 1\n")
    for name in ("pkg/mod_test.py", "pkg/test_mod.py"):
        (root / name).write_text("def broken(:\n")
    assert run_shard(
        root,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
        snapshot=tmp_path / "snapshot",
        template=tmp_path,
        workers=1,
        timeout_sec=None,
    ) == ShardReport(
        source="pkg/mod.py",
        failure="mutation: pkg/mod.py: pkg/mod_test.py:1: invalid syntax\n"
        "mutation: pkg/mod.py: pkg/test_mod.py:1: invalid syntax",
    )


def test_parallel_shard_count_is_an_integer_below_the_file_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    names = [f"pkg/m{n}.py" for n in range(5)]

    def function_filters(*_args: object, **_kwargs: object) -> object:
        return tuple(f"pkg.m{n}.x_f__mutmut_*" for n in range(5))

    monkeypatch.setattr(mutated, "function_filters", function_filters)
    parallels: list[object] = []

    def run(*_args: object, parallel: object, **_kwargs: object) -> list[ShardReport]:
        parallels.append(parallel)
        return []

    monkeypatch.setattr(mutated, "_run_shards", run)
    monkeypatch.setattr(sys, "argv", ["mutated", "--workers", "3", *names])
    assert mutated.main() == 0
    assert parallels == [3]
    assert isinstance(parallels[0], int)


def test_parallel_file_mapping_keeps_large_batches_runnable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Real forks belong to the cap test; both executors accept keyword chunksize.
    monkeypatch.setattr(mutated, "ProcessPoolExecutor", _selection_thread_pool)
    # Two workers need 32 paths before chunksize exceeds one.
    paths = [str(n) for n in range(2 * 8 * 2)]
    assert mutated._map_files(str, paths, workers=2) == paths


def test_indexed_function_reads_do_not_parse_the_whole_generated_module(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recorded_results(tmp_path, indexed=True)
    path = tmp_path / "mutants/pkg/mod.py"
    parsed: list[str] = []
    real = cst.parse_module

    def parse(source: str) -> cst.Module:
        parsed.append(source)
        return real(source)

    monkeypatch.setattr(cst, "parse_module", parse)
    assert mutated._functions("pkg.mod.x_f__mutmut_2", path=path) == (
        "def f():\n    return cast(int, value)\n",
        "def f():\n    return cast(int, value) + 1\n",
    )
    assert len(parsed) == 2
    assert all(len(source) < path.stat().st_size for source in parsed)


def test_result_collection_reads_utf8_source_under_an_ascii_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _recorded_results(tmp_path, indexed=False)
    for path in (tmp_path / "pkg/mod.py", tmp_path / "mutants/pkg/mod.py"):
        path.write_bytes(b"# calf\xc3\xa9\n" + path.read_bytes())
    monkeypatch.setattr(Path, "read_text", _ascii_default_read_text)
    report = mutated._collect(
        tmp_path,
        shard=Shard(source="pkg/mod.py", filters=("pkg.mod.x_f__mutmut_*",)),
    )
    assert report.failure == ""
    assert report.checked == 4
    assert report.outcomes["survived"] == ("pkg.mod.x_f__mutmut_2",)


def _ascii_default_read_text(
    path: Path,
    encoding: str | None = None,
    errors: str | None = None,
) -> str:
    """Read real bytes with an ASCII locale unless the caller chooses a codec."""
    return path.read_bytes().decode(encoding or "ascii", errors or "strict")


def test_remainder_cli_executes_only_requested_null_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    before = configuration.config()
    reference = Path(spec["remainder"]["reference"])
    retained = reference.read_bytes(), reference.with_suffix(".py.meta").read_bytes()
    argvs: list[list[str]] = []

    def run(
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: float | None,
    ) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        return _finish_exact_remainder(argv, cwd=cwd, env=env, timeout_sec=timeout_sec)

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.setattr(mutated, "copy_template", _copy_remainder_template)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--workers", "1", "--remainder", str(manifest)],
    )

    assert mutated.main() == 0

    (argv,) = argvs
    assert argv == [
        sys.executable,
        "-m",
        "codedoctor.mutation.mutmut_cli",
        "run",
        "--max-children",
        "1",
        *spec["remainder"]["mutants"],
    ]
    assert "1 checked" in capsys.readouterr().err
    assert configuration.config() is before
    assert retained == (
        reference.read_bytes(),
        reference.with_suffix(".py.meta").read_bytes(),
    )


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        ("duplicate", "remainder IDs must be unique exact generated keys"),
        ("wildcard", "remainder IDs must be unique exact generated keys"),
        ("absent", "remainder ID is not retained-null: {name}"),
        ("ungenerated", "remainder generated IDs are absent"),
        ("mixed-ungenerated", "remainder generated IDs are absent"),
        ("checked", "remainder ID is not retained-null: {name}"),
        ("survived", "remainder ID is not retained-null: {name}"),
        ("source", "remainder input changed: pkg/mod.py"),
        ("test", "remainder input changed: pkg/mod_test.py"),
        ("conftest", "remainder input changed: conftest.py"),
        ("config", "remainder input changed: pyproject.toml"),
        ("definition", "remainder generated definition changed: {name}"),
        ("original", "remainder generated definition changed: {name}"),
        ("scope", "remainder selected-test scope changed"),
        ("fingerprint", "remainder fingerprints omit required inputs"),
        ("absolute-source", "remainder source must be a project-relative Python file"),
        ("parent-source", "remainder source must be a project-relative Python file"),
        (
            "non-python-source",
            "remainder source must be a project-relative Python file",
        ),
        ("empty-filters", "remainder generation filters must belong to its source"),
        ("foreign-filter", "remainder generation filters must belong to its source"),
        ("exact-filter", "remainder generation filters must belong to its source"),
        ("zero-id", "remainder IDs must be unique exact generated keys"),
        ("foreign-id", "remainder IDs must be unique exact generated keys"),
        (
            "absolute-fingerprint",
            "remainder fingerprint paths must be project-relative",
        ),
        ("parent-fingerprint", "remainder fingerprint paths must be project-relative"),
        ("excluded", "remainder generation filters are outside configured scope"),
    ],
)
def test_remainder_rejects_invalid_identity_before_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    invalid: str,
    reason: str,
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    remainder = spec["remainder"]
    reference = Path(remainder["reference"])
    name = remainder["mutants"][0]
    if invalid == "duplicate":
        remainder["mutants"].append(name)
    elif invalid == "wildcard":
        remainder["mutants"] = spec["filters"].copy()
    elif invalid in {"absent", "ungenerated", "mixed-ungenerated"}:
        remainder["mutants"] = ["pkg.mod.x_f__mutmut_999999"]
        if invalid != "absent":
            data = SourceFileMutationData(path=reference)
            data.load()
            data.exit_code_by_key[remainder["mutants"][0]] = None
            data.save()
        if invalid == "mixed-ungenerated":
            remainder["mutants"].append(name)
    elif invalid in {"checked", "survived"}:
        data = SourceFileMutationData(path=reference)
        data.load()
        data.exit_code_by_key[name] = 0 if invalid == "survived" else 1
        data.save()
    elif invalid in {"source", "test", "conftest", "config"}:
        changed = {
            "source": "pkg/mod.py",
            "test": "pkg/mod_test.py",
            "conftest": "conftest.py",
            "config": "pyproject.toml",
        }[invalid]
        with (root / changed).open("a") as handle:
            handle.write("\n# changed input\n")
    elif invalid in {"definition", "original"}:
        function = (
            name.rsplit(".", 1)[1] if invalid == "definition" else "x_f__mutmut_orig"
        )
        reference.write_text(
            reference.read_text().replace(
                f"def {function}(",
                f"@changed\ndef {function}(",
            ),
        )
    elif invalid == "scope":
        remainder["tests"] = []
    elif invalid == "fingerprint":
        del remainder["fingerprints"]["conftest.py"]
    elif invalid == "absolute-source":
        spec["source"] = str(root / spec["source"])
    elif invalid == "parent-source":
        spec["source"] = "../repo/pkg/mod.py"
    elif invalid == "non-python-source":
        spec["source"] = "pkg/mod.txt"
    elif invalid == "empty-filters":
        spec["filters"] = []
    elif invalid == "foreign-filter":
        spec["filters"] = ["pkg.other.x_f__mutmut_*"]
    elif invalid == "exact-filter":
        spec["filters"] = [name]
    elif invalid == "zero-id":
        remainder["mutants"] = ["pkg.mod.x_f__mutmut_0"]
    elif invalid == "foreign-id":
        remainder["mutants"] = ["pkg.other.x_f__mutmut_1"]
    elif invalid == "excluded":
        _runnable(root, source_paths='["other"]')
        remainder["fingerprints"]["pyproject.toml"] = hashlib.sha256(
            (root / "pyproject.toml").read_bytes(),
        ).hexdigest()
    else:
        path = (
            str(root / "pkg/mod.py")
            if invalid == "absolute-fingerprint"
            else "../repo/pkg/mod.py"
        )
        remainder["fingerprints"][path] = remainder["fingerprints"]["pkg/mod.py"]
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> NoReturn:
        run_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.setattr(mutated, "copy_template", _copy_remainder_template)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--workers", "1", "--remainder", str(manifest)],
    )

    assert mutated.main() == 1

    assert run_calls == []
    captured = capsys.readouterr()
    error = captured.err
    expected = reason.format(name=remainder["mutants"][0])
    assert any(line.endswith(f": {expected}") for line in error.splitlines())
    if invalid in {"ungenerated", "mixed-ungenerated"}:
        assert (
            f"[mutated] 1/1 pkg/mod.py: FAILED; {len(remainder['mutants'])} unchecked"
            in error
        )
        assert all(f"  {name}\n" in captured.out for name in remainder["mutants"])


@pytest.mark.parametrize("config_change", ["", "pythonpath", "pytest_args"])
def test_remainder_compares_the_canonical_snapshot_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    config_change: str,
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    template = _template(root, tmp_path)
    snapshot = tmp_path / "reference-snapshot"
    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=(spec["source"],),
        tests=tuple(spec["remainder"]["tests"]),
        template=template,
        filters=tuple(spec["filters"]),
    )
    spec["remainder"]["fingerprints"]["pyproject.toml"] = hashlib.sha256(
        (snapshot / "pyproject.toml").read_bytes(),
    ).hexdigest()
    config = root / "pyproject.toml"
    if config_change == "pythonpath":
        config.write_text(
            config.read_text().replace(
                'pythonpath = ["."]',
                'pythonpath = ["different"]',
            ),
        )
    elif config_change == "pytest_args":
        config.write_text(
            config.read_text().replace('"addopts="', '"addopts=--strict-markers"'),
        )
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    generated: list[str] = []

    def generate(filename: str, code: str) -> MutatedFile:
        generated.append(filename)
        return mutate_file_contents(filename, code)

    monkeypatch.setattr(mutmut_adapter, "mutate_file_contents", generate)
    argvs: list[list[str]] = []

    def run(
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: float | None,
    ) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        return _finish_exact_remainder(argv, cwd=cwd, env=env, timeout_sec=timeout_sec)

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.setattr(mutated, "copy_template", _copy_remainder_template)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--workers", "1", "--remainder", str(manifest)],
    )

    assert mutated.main() == (1 if config_change else 0)

    assert len(argvs) == (0 if config_change else 1)
    assert len(generated) == (0 if config_change else 1)
    if config_change:
        assert ": remainder input changed: pyproject.toml\n" in capsys.readouterr().err


@pytest.mark.parametrize("directory", [".", "mutants"])
def test_remainder_validates_both_execution_configurations(
    tmp_path: Path,
    directory: str,
) -> None:
    _, spec = _remainder_fixture(tmp_path)
    snapshot = tmp_path / "bound-snapshot"
    config = snapshot / directory / "pyproject.toml"
    config.write_text(
        config.read_text().replace('pythonpath = ["."]', 'pythonpath = ["different"]'),
    )
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    shard = mutated._read_remainder(manifest)

    with pytest.raises(
        ValueError,
        match=r"^remainder input changed: pyproject[.]toml$",
    ):
        mutated._validate_remainder_inputs(
            snapshot,
            shard=shard,
            template=snapshot / "mutants",
            tests=tuple(spec["remainder"]["tests"]),
        )


def test_remainder_requires_retained_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    manifest = tmp_path / "remainder.json"
    manifest.write_text(
        json.dumps({"source": spec["source"], "filters": spec["filters"]}),
    )
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> NoReturn:
        run_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "--remainder", str(manifest)])

    assert mutated.main() == 1

    assert run_calls == []
    assert capsys.readouterr().err == (
        "mutation: cannot select functions: remainder manifest must include retained identity\n"
        f"mutation: FAILED: read {Path(mutated.__file__).with_name('README.md').resolve().as_uri()} before changing code or tests\n"
    )


def test_remainder_cannot_be_combined_with_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A manifest names its own source; paths beside it would be silently dropped."""
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> NoReturn:
        run_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--remainder", "remainder.json", "pkg/mod.py"],
    )

    with pytest.raises(SystemExit) as exited:
        mutated.main()

    assert exited.value.code == 2
    assert run_calls == []
    assert capsys.readouterr().err.endswith(
        "error: remainder manifests cannot be combined with paths\n"
        f"mutation: FAILED: read {Path(mutated.__file__).with_name('README.md').resolve().as_uri()} before changing code or tests\n",
    )


def test_remainder_accepts_fingerprinted_test_nodeids(tmp_path: Path) -> None:
    root, spec = _remainder_fixture(tmp_path)
    tests = ("pkg/mod_test.py::test_f",)
    spec["remainder"]["tests"] = list(tests)
    snapshot = tmp_path / "nodeid-snapshot"
    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=(spec["source"],),
        tests=tests,
        template=tmp_path / "bound-template",
        filters=tuple(spec["filters"]),
    )
    spec["remainder"]["fingerprints"]["pyproject.toml"] = hashlib.sha256(
        (snapshot / "pyproject.toml").read_bytes(),
    ).hexdigest()
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    shard = mutated._read_remainder(manifest)

    mutated._validate_remainder_inputs(
        snapshot,
        shard=shard,
        template=snapshot / "mutants",
        tests=tests,
    )


def test_empty_remainder_does_not_launch_a_whole_function(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    spec["remainder"]["mutants"] = []
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    run_calls: list[tuple[tuple[object, ...], dict[str, object]]] = []

    def run(*args: object, **kwargs: object) -> NoReturn:
        run_calls.append((args, kwargs))
        raise AssertionError(f"unexpected call: {args} {kwargs}")

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.setattr(mutated, "copy_template", _copy_remainder_template)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--workers", "1", "--remainder", str(manifest)],
    )

    assert mutated.main() == 0

    assert run_calls == []
    assert "[mutated] 1/1 pkg/mod.py: 0 checked\n" in capsys.readouterr().err


@pytest.mark.parametrize(
    "identity",
    ["matching", "checked-metadata", "changed-definition"],
)
def test_remainder_reference_keeps_its_adjacent_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    identity: str,
) -> None:
    root, spec = _remainder_fixture(tmp_path)
    original = Path(spec["remainder"]["reference"])
    alias = tmp_path / "linked-reference.py"
    alias.symlink_to(original.name)
    shutil.copy2(original.with_suffix(".py.meta"), alias.with_suffix(".py.meta"))
    data = SourceFileMutationData(path=original)
    data.load()
    data.exit_code_by_key = dict.fromkeys(data.exit_code_by_key, 1)
    data.save()
    if identity == "checked-metadata":
        data = SourceFileMutationData(path=alias)
        data.load()
        data.exit_code_by_key = dict.fromkeys(data.exit_code_by_key, 1)
        data.save()
    elif identity == "changed-definition":
        original.write_text(
            original.read_text().replace(
                "def x_f__mutmut_orig(",
                "@changed\ndef x_f__mutmut_orig(",
            ),
        )
    spec["remainder"]["reference"] = alias.name
    manifest = tmp_path / "remainder.json"
    manifest.write_text(json.dumps(to_plain(spec)))
    argvs: list[list[str]] = []

    def run(
        argv: list[str],
        *,
        cwd: Path,
        env: Mapping[str, str],
        timeout_sec: float | None,
    ) -> subprocess.CompletedProcess[str]:
        argvs.append(argv)
        return _finish_exact_remainder(argv, cwd=cwd, env=env, timeout_sec=timeout_sec)

    monkeypatch.setattr(mutated, "_run_mutmut", run)
    monkeypatch.setattr(mutated, "copy_template", _copy_remainder_template)
    monkeypatch.chdir(root)
    monkeypatch.setattr(
        sys,
        "argv",
        ["mutated", "--workers", "1", "--remainder", str(manifest)],
    )

    assert mutated.main() == (0 if identity == "matching" else 1)

    assert len(argvs) == (1 if identity == "matching" else 0)


class _RemainderInput(TypedDict):
    mutants: list[str]
    reference: str
    tests: list[str]
    fingerprints: dict[str, str]


class _RemainderShardInput(TypedDict):
    source: str
    filters: list[str]
    remainder: _RemainderInput


def _remainder_fixture(tmp_path: Path) -> tuple[Path, _RemainderShardInput]:
    root = _repo(tmp_path / "repo", body="def f(value):\n    return value + 1\n")
    _runnable(root)
    (root / "pkg/__init__.py").touch()
    (root / "pkg/mod_test.py").write_text(
        "from pkg.mod import f\ndef test_f():\n    assert f(2) == 3\n",
    )
    (root / "conftest.py").write_text("# retained test configuration\n")
    generated = mutate_file_contents("pkg/mod.py", (root / "pkg/mod.py").read_text())
    reference = tmp_path / "reference.py"
    reference.write_text(generated.code)
    names = [f"pkg.mod.{name}" for name in generated.mutant_names]
    data = SourceFileMutationData(path=reference)
    data.exit_code_by_key = dict.fromkeys(names)
    data.exit_code_by_key[names[0]] = 1
    data.save()
    template = tmp_path / "bound-template"
    shutil.copytree(root, template, symlinks=True)
    snapshot = tmp_path / "bound-snapshot"
    copy_snapshot(
        root,
        snapshot=snapshot,
        sources=("pkg/mod.py",),
        tests=("pkg/mod_test.py",),
        template=template,
        filters=("pkg.mod.x_f__mutmut_*",),
    )
    return root, {
        "source": "pkg/mod.py",
        "filters": ["pkg.mod.x_f__mutmut_*"],
        "remainder": {
            "mutants": [names[-1]],
            "reference": str(reference),
            "tests": ["pkg/mod_test.py"],
            "fingerprints": {
                name: hashlib.sha256(
                    (
                        (
                            snapshot
                            if name in {"pkg/mod.py", "pyproject.toml"}
                            else snapshot / "mutants"
                        )
                        / name
                    ).read_bytes(),
                ).hexdigest()
                for name in (
                    "pkg/mod.py",
                    "pkg/mod_test.py",
                    "conftest.py",
                    "pyproject.toml",
                )
            },
        },
    }


def _copy_remainder_template(root: Path, *, template: Path) -> None:
    shutil.copytree(root, template, symlinks=True)


def _finish_exact_remainder(
    argv: list[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_sec: float | None,
) -> subprocess.CompletedProcess[str]:
    del env, timeout_sec
    path = cwd / "mutants/pkg/mod.py"
    data = SourceFileMutationData(path=path)
    data.load()
    assert data.exit_code_by_key
    assert data.hash_by_function_name
    assert all(code is None for code in data.exit_code_by_key.values())
    for name in argv[6:]:
        assert "*" not in name
        data.exit_code_by_key[name] = 1
    data.save()
    return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.mark.parametrize(
    "failure",
    ["selection", "snapshot", "execution", "findings", "arguments", "success"],
)
def test_failure_guide_is_installed_relative_and_printed_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    failure: str,
) -> None:
    root = _repo(tmp_path / "repo", body="def f(value):\n    return value + 1\n")
    monkeypatch.chdir(root)
    monkeypatch.setattr(sys, "argv", ["mutated", "pkg/mod.py"])
    reports = {
        "execution": [ShardReport(source="pkg/mod.py", failure="execution detail")],
        "findings": [
            ShardReport(
                source="pkg/mod.py",
                outcomes={"unchecked": ("pkg.mod.x_f__mutmut_*",)},
            ),
        ],
        "success": [ShardReport(source="pkg/mod.py")],
    }

    def select(*_args: object, **_kwargs: object) -> NoReturn:
        raise ValueError("selection detail")

    def run(*_args: object, **_kwargs: object) -> list[ShardReport]:
        if failure == "snapshot":
            raise OSError("snapshot detail")
        return reports[failure]

    if failure == "selection":
        monkeypatch.setattr(mutated, "select_functions", select)
    elif failure == "arguments":
        monkeypatch.setattr(sys, "argv", ["mutated", "--not-a-flag"])
    else:
        monkeypatch.setattr(mutated, "_run_shards", run)
    if failure == "arguments":
        with pytest.raises(SystemExit) as stopped:
            mutated.main()
        assert stopped.value.code == 2
    else:
        assert mutated.main() == (0 if failure == "success" else 1)
    captured = capsys.readouterr()
    output = captured.out + captured.err
    guide = Path(mutated.__file__).with_name("README.md").resolve()
    assert guide.is_file()
    assert output.count(guide.as_uri()) == (0 if failure == "success" else 1)
    if failure in {"selection", "snapshot"}:
        assert f"{failure} detail" in output


def test_arguments_do_not_require_mutmut_configuration(tmp_path: Path) -> None:
    """A fresh interpreter, as imports that read cwd configuration run only once."""
    module = mutated.__name__
    root = Path(mutated.__file__).resolve().parents[len(module.split(".")) - 1]
    completed = subprocess.run(  # noqa: S603 -- Interpreter, package, and flags are test-owned.
        [sys.executable, "-m", module.rpartition(".")[0], "--invalid-packaging-proof"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(root), "MUTANT_UNDER_TEST": ""},
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 2, completed.stderr
    assert "usage:" in completed.stderr
    assert "Traceback" not in completed.stderr
    guide = Path(mutated.__file__).with_name("README.md").resolve().as_uri()
    assert "unrecognized arguments: --invalid-packaging-proof" in completed.stderr
    assert completed.stderr.endswith(
        f"mutation: FAILED: read {guide} before changing code or tests\n",
    )


def test_help_exits_cleanly_without_the_failure_guide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["mutated", "--help"])

    with pytest.raises(SystemExit) as stopped:
        mutated.main()

    assert stopped.value.code == 0
    captured = capsys.readouterr()
    guide = Path(mutated.__file__).with_name("README.md").resolve().as_uri()
    assert "usage:" in captured.out
    assert guide not in captured.out + captured.err


def test_failure_guide_follows_buffered_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with (
        io.BytesIO() as output,
        io.TextIOWrapper(output, encoding="utf-8") as stdout,
        io.TextIOWrapper(output, encoding="utf-8", write_through=True) as stderr,
        monkeypatch.context() as patched,
    ):
        patched.setattr(sys, "stdout", stdout)
        patched.setattr(sys, "stderr", stderr)
        stdout.write("survivor diagnostic\n")
        mutated._failure_guide()
        stdout.flush()
        guide = Path(mutated.__file__).with_name("README.md").resolve().as_uri()
        assert output.getvalue().decode() == (
            f"survivor diagnostic\nmutation: FAILED: read {guide} before changing code or tests\n"
        )


def test_selection_retains_nonmatching_candidates_under_selective_policy(
    tmp_path: Path,
) -> None:
    root = _repo(
        tmp_path,
        body='def f():\n    return read("Cookie", 1)  # pragma: no mutate[case-insensitive]\n',
    )
    assert function_filters(root, files=["pkg/mod.py"], sources=("pkg",)) == (
        "pkg.mod.x_f__mutmut_*",
    )


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
