"""Prove selective policies filter native candidates before IDs and execution."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, cast

import ast
import dataclasses
import functools
import gc
import importlib
import inspect
import json
import os
import runpy
import sys
import tempfile
import time
import tokenize

from _pytest.unraisableexception import gc_collect_iterations_key
from mutmut import (
    __main__ as mutmut_main,
    configuration,
)
from mutmut.mutation import (
    data as mutation_data,
    file_mutation,
    trampoline,
)
from mutmut.mutation.data import SourceFileMutationData
from mutmut.mutation.diff_apply import read_mutant_function
from mutmut.mutation.pragma_handling import get_ignored_lines
from mutmut.mutation.trampoline_templates import mangle_function_name
from mutmut.runners.harness import BadTestExecutionCommandsException, PytestRunner
from mutmut.state import state

import libcst as cst
import pytest

from codedoctor.mutation import mutmut_adapter


if TYPE_CHECKING:
    from collections.abc import Iterator

    from mutmut.mutation.file_mutation import MutatedFile


pytest_plugins = ("pytester",)


@pytest.fixture(autouse=True)
def adapter_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Isolate native configuration, patches, generated files, and caches."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["mod.py"]\n',
    )
    monkeypatch.chdir(tmp_path)
    configuration.reset_config()
    monkeypatch.setattr(
        file_mutation,
        "create_mutations",
        file_mutation.create_mutations,
    )
    monkeypatch.setattr(
        file_mutation,
        "compute_function_hashes",
        file_mutation.compute_function_hashes,
    )
    monkeypatch.setattr(
        mutmut_main,
        "create_mutants_for_file",
        mutmut_main.create_mutants_for_file,
    )
    monkeypatch.setattr(
        file_mutation,
        "_compute_mutated_function_hashes",
        file_mutation._compute_mutated_function_hashes,
    )
    monkeypatch.setattr(
        mutmut_main,
        "setup_source_paths",
        mutmut_adapter._NATIVE_SETUP_PATHS,
    )
    monkeypatch.setattr(PytestRunner, "execute_pytest", PytestRunner.execute_pytest)
    monkeypatch.setattr(mutation_data, "json", json)
    monkeypatch.setattr(mutation_data, "astuple", dataclasses.astuple)
    mutmut_adapter.activate()
    yield
    configuration.reset_config()


def _generate(source: str, *, covered_lines: set[int] | None = None) -> MutatedFile:
    return file_mutation.mutate_file_contents(
        "mod.py",
        source,
        covered_lines=covered_lines,
    )


def _variants(generated: MutatedFile) -> list[str]:
    module = cst.parse_module(generated.code)
    return [
        cst.Module([read_mutant_function(module, name)]).code
        for name in generated.mutant_names
    ]


@pytest.mark.parametrize("prefix", ["", "# noqa: X -- note "])
def test_case_candidates_are_removed_before_ids_and_rendering(prefix: str) -> None:
    source = (
        'def f():\n    return read("Cookie", 1)  '
        f"{prefix}# pragma: no mutate[case-insensitive]\n"
    )
    native = _generate(source.replace("[case-insensitive]", ""))
    assert not native.mutant_names
    generated = _generate(source)
    variants = _variants(generated)
    assert variants
    assert any('"XXCookieXX"' in variant for variant in variants)
    assert any("read(None, 1)" in variant for variant in variants)
    assert any("read(1)" in variant for variant in variants)
    assert any('"Cookie", 2' in variant for variant in variants)
    assert all(
        '"cookie"' not in variant and '"COOKIE"' not in variant for variant in variants
    )
    assert list(generated.mutant_names) == [
        f"x_f__mutmut_{index}" for index in range(1, len(variants) + 1)
    ]
    assert '"cookie"' not in generated.code


@pytest.mark.parametrize(
    "source",
    [
        'def f():\n    raise ValueError("Bad input")  # pragma: no mutate[diagnostic-text]\n',
        'def f():  # pragma: no mutate[diagnostic-text] block\n    raise ValueError("Bad input")\n',
        'def f():\n    # pragma: no mutate[diagnostic-text] block\n    raise ValueError("Bad input")\n',
        '# pragma: no mutate[diagnostic-text] start\ndef f():\n    raise ValueError("Bad input")\n# pragma: no mutate end\n',
        'class C:  # pragma: no mutate[diagnostic-text] block\n    @staticmethod\n    def f():\n        raise ValueError("Bad input")\n',
        'def f():\n    raise ValueError(\n        "Bad input",  # pragma: no mutate[diagnostic-text]\n    )\n',
    ],
)
def test_native_scopes_remove_only_matching_strings(source: str) -> None:
    generated = _generate(source)
    variants = _variants(generated)
    assert variants
    assert all("XXBad inputXX" not in variant for variant in variants)
    assert all('"bad input"' not in variant for variant in variants)
    assert any(
        "ValueError(None)" in variant or "        None," in variant
        for variant in variants
    )


@pytest.mark.parametrize(
    "labels",
    [
        "diagnostic-text, case-insensitive",
        "case-insensitive, diagnostic-text",
        "diagnostic-text, case-insensitive, diagnostic-text",
    ],
)
def test_labels_are_match_any_sets_and_count_every_matching_label(labels: str) -> None:
    generated = _generate(
        f'def f():\n    return read("Cookie")  # pragma: no mutate[{labels}]\n',
    )
    assert _variants(generated) == [
        "def f():\n    return read(None)  # pragma: no mutate[" + labels + "]\n",
    ]


@pytest.mark.parametrize(
    "marker",
    [
        "[]",
        "[unknown]",
        "[case-insensitive,]",
        "[case-insensitive,,diagnostic-text]",
        "[case-insensitive",
        "[case-insensitive]]",
        "[case-insensitive] bogus",
        "[case-insensitive] start",
        "[case-insensitive] end",
        " [case-insensitive]",
    ],
)
@pytest.mark.parametrize("prefix", ["", "# noqa: X -- note "])
def test_invalid_selective_syntax_fails_closed(marker: str, prefix: str) -> None:
    with pytest.raises(ValueError, match=r"mod\.py:2"):
        _generate(
            f'def f():\n    return "Cookie"  {prefix}# pragma: no mutate{marker}\n',
        )


@pytest.mark.parametrize(
    "comment",
    [
        "# pyrefly: ignore[bad-override] -- Narrower on purpose.",
        "# ty: ignore[invalid-assignment]",
        "# noqa: SLF001",
    ],
)
def test_a_skip_pragma_before_another_comment_reads_only_its_own_syntax(
    comment: str,
) -> None:
    """The harness prefixes an unselected header's comment; its brackets are not labels."""
    source = (
        f"def skipped(x):  # pragma: no mutate block {comment}\n    return x + 1\n\n"
        "def kept(x):\n    return x + 2\n"
    )
    generated = _generate(source)
    assert generated.mutant_names
    assert all(name.startswith("x_kept__mutmut_") for name in generated.mutant_names)
    assert mutmut_adapter._function_hashes(source)


@pytest.mark.parametrize(
    ("comment", "spans"),
    [
        ("# pragma: no mutate", [(7, 26, "bare", ())]),
        (
            (
                "# noqa: X # pragma: no mutate block # pragma: no mutate[truthiness]"
                " # pragma: no mutate"
            ),
            [
                (17, 43, "block", ()),
                (43, 75, "bare", ("truthiness",)),
                (75, 94, "bare", ()),
            ],
        ),
        (
            "# pragma: no mutate block -- Why. # pragma: no mutate",
            [(7, 60, "block", ())],
        ),
        ("# pragma: no mutate block and more words", [(7, 47, "block", ())]),
        ("# pragma: no mutate block, first, second", [(7, 47, "block", ())]),
        ("# pragma: no mutate[truthiness] block", [(7, 44, "block", ("truthiness",))]),
    ],
)
def test_directives_record_each_pragma_span_mode_and_labels(
    comment: str,
    spans: list[tuple[int, int, str, tuple[str, ...]]],
) -> None:
    """Each pragma spans to the next one, or to the comment's end after ``--``."""
    source = f"def f():\n    x  {comment}\n"
    assert list(mutmut_adapter._directives("mod.py", source=source)) == [
        mutmut_adapter._Directive(
            line=2,
            column=column,
            end_column=end_column,
            labels=frozenset(labels),
            mode=mode,
            standalone=False,
        )
        for column, end_column, mode, labels in spans
    ]


@pytest.mark.parametrize(
    ("comment", "message"),
    [
        ("# pragma: no mutate truthiness]", "invalid selective mutation pragma"),
        ("# pragma: no mutate[truthiness", "invalid selective mutation pragma"),
        ("# pragma: no mutate[nonsense]", "unknown or empty mutation label"),
        ("# pragma: no mutate[truthiness] start", "start must be standalone"),
    ],
)
def test_directive_errors_name_the_line_of_the_pragma(
    comment: str,
    message: str,
) -> None:
    source = f"def f():\n    x  {comment}\n"
    with pytest.raises(ValueError, match=rf"^mod\.py:2: {message}$"):
        mutmut_adapter._directives("mod.py", source=source)


def test_a_selective_pragma_before_another_comment_keeps_its_labels() -> None:
    source = (
        'def f():\n    return read("Cookie", 1)  '
        "# pragma: no mutate[case-insensitive] # noqa: X[y]\n"
    )
    variants = _variants(_generate(source))
    assert variants
    assert all(
        '"cookie"' not in variant and '"COOKIE"' not in variant for variant in variants
    )


@pytest.mark.parametrize(
    "label",
    ["ignored-argument", "temporary-name", "equal-length-zip", "buffer-size"],
)
def test_deferred_labels_are_unknown(label: str) -> None:
    with pytest.raises(ValueError, match="unknown or empty mutation label"):
        _generate(f"def f():\n    return 1  # pragma: no mutate[{label}]\n")


@pytest.mark.parametrize("label", ["diagnostic-text", "case-insensitive", "truthiness"])
def test_unused_labels_are_checked_against_generated_candidates(label: str) -> None:
    with pytest.raises(ValueError, match=rf"mod.py:2: unused.*{label}"):
        _generate(f"def f():\n    return 1  # pragma: no mutate[{label}]\n")


def test_one_matching_label_does_not_hide_an_unused_label() -> None:
    with pytest.raises(ValueError, match=r"unused.*case-insensitive"):
        _generate(
            'def f():\n    return "123"  # pragma: no mutate[diagnostic-text, case-insensitive]\n',
        )


@pytest.mark.parametrize(
    "source",
    [
        "@cache\ndef f():\n    return 1  # pragma: no mutate[case-insensitive]\n",
        "def f():  # pragma: no mutate block\n    return 1  # pragma: no mutate[case-insensitive]\n",
    ],
)
def test_unexamined_native_scopes_defer_unused_labels(source: str) -> None:
    assert not _generate(source).mutant_names


def test_uncovered_scopes_defer_unused_labels() -> None:
    assert not _generate(
        "def f():\n    return 1  # pragma: no mutate[case-insensitive]\n",
        covered_lines=set(),
    ).mutant_names


@pytest.mark.parametrize(
    ("literal", "forbidden", "retained"),
    [
        ('"Bad {name}"', '"XXBad {name}XX"', '"BAD {NAME}"'),
        ('"Bad %s"', '"XXBad %sXX"', '"BAD %S"'),
        ('"Bad {value:.2f}"', '"XXBad {value:.2f}XX"', '"BAD {VALUE:.2F}"'),
    ],
)
def test_diagnostic_fields_remain_protected(
    literal: str,
    forbidden: str,
    retained: str,
) -> None:
    variants = _variants(
        _generate(
            f"def f():\n    return warn({literal})  # pragma: no mutate[diagnostic-text]\n",
        ),
    )
    assert all(forbidden not in variant for variant in variants)
    assert any(retained in variant for variant in variants)


def test_same_line_multiple_literals_keep_the_existing_predicate() -> None:
    with pytest.raises(ValueError, match=r"unused.*diagnostic-text"):
        _generate(
            'def f():\n    return warn("Bad", "Other")  # pragma: no mutate[diagnostic-text]\n',
        )


def test_policy_is_per_source_without_cross_visitor_leakage() -> None:
    selective = 'def f():\n    return "Cookie"  # pragma: no mutate[case-insensitive]\n'
    plain = selective.partition("  #")[0] + "\n"
    assert len(_generate(plain).mutant_names) == 3
    assert len(_generate(selective).mutant_names) == 1
    assert len(_generate(plain).mutant_names) == 3


def test_effective_policy_changes_native_hashes_including_inherited_scopes() -> None:
    plain = 'class C:\n    def f(self):\n        return "Cookie"\n'
    case = plain.replace(
        "class C:",
        "class C:  # pragma: no mutate[case-insensitive] block",
    )
    diagnostic = case.replace("case-insensitive", "diagnostic-text")
    assert (
        _generate(plain).hash_by_function_name != _generate(case).hash_by_function_name
    )
    assert file_mutation.compute_function_hashes(
        case,
    ) != file_mutation.compute_function_hashes(diagnostic)
    assert ast.dump(ast.parse(plain)) == ast.dump(ast.parse(case))


def test_set_order_duplicates_and_prose_do_not_change_native_hashes() -> None:
    source = 'def f():\n    return read("Cookie")  # pragma: no mutate[diagnostic-text, case-insensitive]\n'
    variant = source.replace(
        "diagnostic-text, case-insensitive]",
        "case-insensitive, diagnostic-text, case-insensitive] -- Explanation.",
    )
    assert (
        _generate(source).hash_by_function_name
        == _generate(variant).hash_by_function_name
    )


@pytest.mark.parametrize(
    "explanation",
    [" -- example # pragma: no mutate", " -- example # pragma: no mutate[unknown]"],
)
def test_explanatory_markers_do_not_change_candidates_or_hashes(
    explanation: str,
) -> None:
    source = 'def f():\n    return read("Cookie", 1)  # pragma: no mutate[case-insensitive]\n'
    expected = _generate(source)
    explained = _generate(source.rstrip("\n") + explanation + "\n")
    assert explained.mutant_names == expected.mutant_names
    assert [variant.replace(explanation, "") for variant in _variants(explained)] == (
        _variants(expected)
    )
    assert explained.hash_by_function_name == expected.hash_by_function_name


def test_adapter_activation_is_idempotent() -> None:
    before = file_mutation.create_mutations
    mutmut_adapter.activate()
    assert file_mutation.create_mutations is before


def test_activation_installs_each_hook_under_its_own_name_over_its_native() -> None:
    installed = {
        "setup_source_paths": (
            mutmut_main.setup_source_paths,  # pyright: ignore[reportPrivateImportUsage] -- Native CLI's imported alias is the patch site checked.
            mutmut_adapter._setup_source_paths,
            None,
        ),
        "compute_function_hashes": (
            file_mutation.compute_function_hashes,
            mutmut_adapter._function_hashes,
            mutmut_adapter._NATIVE_HASHES,
        ),
        "create_mutants_for_file": (
            mutmut_main.create_mutants_for_file,
            mutmut_adapter._create_mutants_for_file,
            mutmut_adapter._NATIVE_CREATE_FILE,
        ),
        "execute_pytest": (
            PytestRunner.execute_pytest,
            mutmut_adapter._execute_pytest,
            mutmut_adapter._NATIVE_EXECUTE,
        ),
    }

    for native_name, (active, hook, native) in installed.items():
        assert active is hook, native_name
        # The natives' names carry no leading underscore.
        assert hook.__name__.startswith("_"), native_name
        if native is not None:
            assert inspect.unwrap(active) is native, native_name


def test_each_run_names_a_fresh_basetemp_under_the_temp_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pytest wipes an explicit basetemp, and a snapshot's children run side by side."""
    ran: list[tuple[list[str], list[object]]] = []
    given = object()

    def native(runner: object, params: list[str], /, *, plugins: list[object]) -> int:
        del runner
        ran.append((params, plugins))
        return 7

    monkeypatch.setattr(mutmut_adapter, "_NATIVE_EXECUTE", native)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    runner = cast(PytestRunner, object())

    codes = [
        mutmut_adapter._execute_pytest(runner, ["-x", "t_test.py"], plugins=[given]),
        mutmut_adapter._execute_pytest(runner, ["-x", "t_test.py"]),
    ]

    assert codes == [7, 7]
    assert [plugins[:-1] for _, plugins in ran] == [[given], []]
    basetemps: list[Path] = []
    for params, _ in ran:
        *kept, basetemp = params
        assert kept == ["-x", "t_test.py"]
        path = Path(basetemp.removeprefix("--basetemp="))
        assert basetemp.startswith("--basetemp=")
        assert (path.parent, path.is_dir()) == (tmp_path, True)
        assert path.name.startswith("basetemp-")
        basetemps.append(path)
    assert basetemps[0] != basetemps[1]


def test_a_run_leaves_the_shared_temp_root_to_its_owners(
    monkeypatch: pytest.MonkeyPatch,
    pytester: pytest.Pytester,
) -> None:
    """Measured: a mutant of the claim's sweep crashed every mutant run's setup.

    The rootdir conftest's basetemp plugin claimed under the shared temp root, and
    swept that root first, through the very code under mutation: before any test
    ran, a mutant raised (filed "suspicious", never decided) or deleted other
    runs' directories. ``pytester`` restores the modules the inner run imports.
    """
    tmp_path = pytester.path
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["mod.py"]\n',
    )
    configuration.reset_config()
    shared = tmp_path / "shared"
    abandoned = shared / "abandoned"
    abandoned.mkdir(parents=True)
    old = time.time() - 2 * 86_400
    os.utime(abandoned, (old, old))
    rootdir = tmp_path / "mutants"
    rootdir.mkdir()
    (rootdir / "pytest.ini").write_text(f"[pytest]\npytest_temp_root = {shared}\n")
    (rootdir / "conftest.py").write_text(
        'pytest_plugins = ("codedoctor.lib.testing.basetemp",)\n',
    )
    (rootdir / "probe_test.py").write_text(
        "from pathlib import Path\n\n\n"
        "def test_where(tmp_path):\n"
        "    Path(__file__).with_name('basetemp').write_text(str(tmp_path.parent))\n",
    )
    runner = PytestRunner()
    monkeypatch.chdir(rootdir)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    claimed = tmp_path / "tmp"
    claimed.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(claimed))

    assert (
        runner.execute_pytest(
            ["-q", "-p", "no:cacheprovider", "probe_test.py"],
            plugins=[_NoUnconfigureCollection()],
        )
        == 0
    )

    assert abandoned.is_dir()
    basetemp = Path((rootdir / "basetemp").read_text())
    assert (basetemp.parent, basetemp.name[:9]) == (claimed, "basetemp-")


@pytest.mark.parametrize(
    ("mutant", "unfrozen"),
    [("pkg.mod.x_f__mutmut_1", 0), ("", 1), ("stats", 1)],
    ids=["mutant", "clean", "stats"],
)
def test_only_a_mutant_run_keeps_the_inherited_heap_frozen(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    mutant: str,
    unfrozen: int,
) -> None:
    """Measured: the rootdir conftest unfroze 555k objects before the last collection.

    That collection then took 0.19 s of each mutant's 0.40 s.
    """
    calls: list[str] = []
    monkeypatch.setattr(gc, "unfreeze", lambda: calls.append("unfreeze"))
    # Named as pytest starts: before the call, it would also choose which variant of
    # the adapter itself runs.
    monkeypatch.setattr(trampoline, "_mutant_under_test", "")
    monkeypatch.setenv("MUTANT_UNDER_TEST", "")
    pytester.makeconftest(
        "import gc\n\nfrom mutmut.mutation import trampoline\n\n\n"
        "def pytest_addoption(parser):\n"
        f"    trampoline.set_mutant_under_test({mutant!r})\n\n\n"
        "def pytest_unconfigure():\n    gc.unfreeze()\n",
    )
    pytester.makepyfile(probe_test="def test_passes():\n    pass\n")
    native = gc.unfreeze

    assert _run_probe(pytester, monkeypatch) == 0

    assert len(calls) == unfrozen
    assert gc.unfreeze is native


def test_pytest_startup_parses_an_installed_package_once_for_every_run(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each start parsed every package's entry points once per ``-p`` it was given.

    It also listed the files of each package that declares a pytest plugin.
    """
    installed = pytester.mkdir("installed")
    _install(installed, name="scanned", group="other")
    monkeypatch.syspath_prepend(str(installed))
    reads: list[str] = []
    native = metadata.PathDistribution.read_text

    def read_text(
        self: metadata.PathDistribution,
        filename: str | os.PathLike[str],
    ) -> str | None:
        text = native(self, filename)
        if text is not None and "scanned:sep" in text:
            reads.append(str(filename))
        return text

    monkeypatch.setattr(metadata.PathDistribution, "read_text", read_text)
    pytester.makepyfile(probe_plugin="", probe_test="def test_passes():\n    pass\n")
    pytester.makeconftest(
        "from importlib import metadata\n\n\n"
        "def pytest_addoption(parser):\n"
        "    assert metadata.distribution('scanned').files == []\n",
    )
    monkeypatch.syspath_prepend(str(pytester.path))

    for _ in range(2):
        assert _run_probe(pytester, monkeypatch, "-p", "probe_plugin") == 0

    assert sorted(reads) == ["RECORD", "entry_points.txt"]


def test_a_test_reads_installed_packages_as_they_are_now(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What startup remembers must not reach the code under test."""
    installed = pytester.mkdir("installed")
    _install(installed, name="changing", group="before")
    monkeypatch.syspath_prepend(str(installed))
    monkeypatch.syspath_prepend(str(pytester.path))
    entry_points = installed / "changing-1.dist-info" / "entry_points.txt"
    pytester.makepyfile(
        probe_plugin="",
        probe_test=(
            "from importlib import metadata\n"
            "from pathlib import Path\n\n\n"
            "def test_reads_the_change():\n"
            f"    Path({str(entry_points)!r}).write_text('[after]\\nx = os:sep\\n')\n"
            "    found = metadata.distribution('changing').entry_points\n"
            "    assert [point.group for point in found] == ['after']\n"
        ),
    )

    assert _run_probe(pytester, monkeypatch, "-p", "probe_plugin") == 0

    [point] = metadata.distribution("changing").entry_points
    assert point.group == "after"


@pytest.mark.parametrize(
    ("failure", "arguments", "error"),
    [
        ("    raise ValueError('broken by the mutant')\n", [], ValueError),
        ("", ["--absent-flag"], BadTestExecutionCommandsException),
    ],
    ids=["hook-raised", "usage-error"],
)
@pytest.mark.parametrize(
    ("mutant", "killed"),
    [("pkg.mod.x_f__mutmut_1", True), ("", False), ("stats", False)],
    ids=["mutant", "clean", "stats"],
)
def test_only_a_mutant_that_keeps_pytest_from_starting_is_killed(
    *,
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
    arguments: list[str],
    error: type[Exception],
    mutant: str,
    killed: bool,
) -> None:
    """Measured: a mutant breaking a conftest hook read "suspicious", never decided.

    Mutmut tests mutants only after the clean run passed, so a pytest that cannot
    start under one was broken by it; any other run keeps the native failure. The
    inner conftest names the run's mutant as pytest starts: set before the call,
    it would also choose which variant of the adapter itself runs.
    """
    (pytester.path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["mod.py"]\n',
    )
    configuration.reset_config()
    pytester.makeconftest(
        "from mutmut.mutation import trampoline\n\n\n"
        "def pytest_addoption(parser):\n"
        f"    trampoline.set_mutant_under_test({mutant!r})\n{failure}",
    )
    pytester.makepyfile(probe_test="def test_passes():\n    pass\n")
    monkeypatch.chdir(pytester.path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(pytester.path))
    before = trampoline.get_mutant_under_test()
    monkeypatch.setenv("MUTANT_UNDER_TEST", before)
    run = functools.partial(
        PytestRunner().execute_pytest,
        ["-q", "-p", "no:cacheprovider", *arguments, "probe_test.py"],
        plugins=[_NoUnconfigureCollection()],
    )
    try:
        if killed:
            assert run() == pytest.ExitCode.TESTS_FAILED
        else:
            with pytest.raises(error):
                run()
    finally:
        trampoline.set_mutant_under_test(before)


@pytest.mark.parametrize("change", ["annotation", "implementation", "previously-empty"])
def test_policy_cache_invalidates_before_native_mtime_reuse(
    change: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = Path("mod.py")
    output = Path("mutants/mod.py")
    output.parent.mkdir()
    source.write_text(
        'def f():\n    return read("Cookie")  # pragma: no mutate[case-insensitive]\n',
    )
    if change == "previously-empty":
        source.write_text(
            'def f():\n    return "Cookie"  # pragma: no mutate[diagnostic-text]\n',
        )
    first = mutmut_main.create_mutants_for_file(source, output)
    assert first.error is None
    data = SourceFileMutationData(path=source)
    data.load()
    data.exit_code_by_key = dict.fromkeys(data.exit_code_by_key, 0)
    data.save()
    if change == "annotation":
        source.write_text(
            source.read_text().replace("case-insensitive", "diagnostic-text"),
        )
    elif change == "previously-empty":
        source.write_text(
            source.read_text().replace("diagnostic-text", "case-insensitive"),
        )
    else:
        monkeypatch.setattr(
            mutmut_adapter,
            "_implementation_hash",
            lambda: "changed-rule",
        )
    os.utime(source, (100, 100))
    os.utime(output, (200, 200))
    result = mutmut_main.create_mutants_for_file(source, output)
    assert not result.unmodified
    data.load()
    assert data.exit_code_by_key
    assert set(data.exit_code_by_key.values()) == {None}
    assert '"cookie"' not in output.read_text()


def test_results_are_saved_on_one_line_that_native_mutmut_reads_back() -> None:
    """Measured: 93% of the parent's time went to indenting this file, once per mutant."""
    source = Path("mod.py")
    output = Path("mutants/mod.py")
    output.parent.mkdir()
    source.write_text("def f():\n    x = read(1)\n    return x\n")
    mutmut_main.create_mutants_for_file(source, output)
    data = SourceFileMutationData(path=source)
    data.load()
    assert data.source_span_by_key
    assert data.removed_span_by_key
    name = next(iter(data.exit_code_by_key))
    data.exit_code_by_key[name] = 1
    data.durations_by_key[name] = 0.25

    data.save()

    assert len(data.meta_path.read_text().splitlines()) == 1
    again = SourceFileMutationData(path=source)
    again.load()
    assert vars(again) == vars(data)


def test_unchanged_policy_reuses_native_results_and_mtime() -> None:
    source = Path("mod.py")
    output = Path("mutants/mod.py")
    output.parent.mkdir()
    source.write_text(
        'def f():\n    return read("Cookie")  # pragma: no mutate[case-insensitive]\n',
    )
    mutmut_main.create_mutants_for_file(source, output)
    data = SourceFileMutationData(path=source)
    data.load()
    data.exit_code_by_key = dict.fromkeys(data.exit_code_by_key, 1)
    data.save()
    os.utime(source, (100, 100))
    os.utime(output, (200, 200))
    result = mutmut_main.create_mutants_for_file(source, output)
    assert result.unmodified
    data.load()
    assert set(data.exit_code_by_key.values()) == {1}
    assert output.stat().st_mtime == 200


@pytest.mark.parametrize(
    "source",
    [
        '# pragma: no mutate[diagnostic-text] start\ndef f():\n    return "Bad"\n',
        '# pragma: no mutate end\ndef f():\n    return "Bad"\n',
        '# pragma: no mutate[diagnostic-text] start\n# pragma: no mutate[case-insensitive] start\ndef f():\n    return "Bad"\n# pragma: no mutate end\n',
    ],
)
def test_native_region_errors_fail_closed(source: str) -> None:
    with pytest.raises(ValueError, match=r"mod\.py"):
        _generate(source)


def test_sequential_regions_ignore_intervening_standalone_line_pragmas() -> None:
    generated = _generate(
        "# pragma: no mutate[diagnostic-text] start\n"
        'def first():\n    return read("Bad")\n'
        "# pragma: no mutate\n"
        "# pragma: no mutate end\n"
        "# pragma: no mutate[case-insensitive] start\n"
        'def second():\n    return "Cookie"\n'
        "# pragma: no mutate end\n",
    )
    variants = _variants(generated)
    assert any("read(None)" in variant for variant in variants)
    assert any('"XXCookieXX"' in variant for variant in variants)
    assert all(
        "XXBadXX" not in variant
        and '"cookie"' not in variant
        and '"COOKIE"' not in variant
        for variant in variants
    )


def test_distinct_scopes_do_not_consume_each_others_labels() -> None:
    variants = _variants(
        _generate(
            'def f():\n    first = read("Cookie")  # pragma: no mutate[case-insensitive]\n    return warn("Bad")  # pragma: no mutate[diagnostic-text]\n',
        ),
    )
    assert any("XXCookieXX" in variant for variant in variants)
    assert all(
        '"cookie"' not in variant and "XXBadXX" not in variant for variant in variants
    )


@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ('read("Cookie", 1)\n', 'read("cookie", 2)\n'),
        ('read("Cookie")\n', "read(None)\n"),
        ('read("Cookie")\n', 'read("Cookie")\n'),
        ('read(b"Cookie")\n', 'read(b"cookie")\n'),
        ('read("Cookie")\n', "read(name)\n"),
        ('read("Cookie")\n', 'read(b"Cookie")\n'),
    ],
)
def test_predicate_rejects_nonlocal_or_non_string_changes(
    original: str,
    mutant: str,
) -> None:
    tokens = mutmut_adapter._tokens(original)
    assert (
        mutmut_adapter._string_change(
            tokens,
            mutant=mutant,
            literal_counts=Counter(
                token.end[0] for token in tokens if token.type == tokenize.STRING
            ),
        )
        is None
    )


@pytest.mark.parametrize("value", ["Broken {", "Broken %", "Broken %("])
def test_malformed_diagnostic_fields_do_not_match(value: str) -> None:
    assert not mutmut_adapter._matches_label(
        value,
        mutant="XX" + value + "XX",
        label="diagnostic-text",
    )


def test_diagnostic_fields_list_every_percent_conversion_in_order() -> None:
    assert mutmut_adapter._diagnostic_fields("%X") == ([], ["%X"])
    assert mutmut_adapter._diagnostic_fields("%s and %d") == ([], ["%s", "%d"])


def test_a_hash_failure_names_the_anonymous_source() -> None:
    with pytest.raises(
        ValueError,
        match=r"^<source>:2: invalid selective mutation pragma$",
    ):
        mutmut_adapter._function_hashes(
            "def f():\n    return 1  # pragma: no mutate[truthiness\n",
        )


def test_a_function_hash_folds_in_each_line_s_policy_relative_to_its_def() -> None:
    """The cache key is the native hash, this adapter, and each line's policy.

    Lines are counted from the ``def``, so moving a function leaves its key
    alone; each carries whether a blanket pragma covers it and its labels.
    """
    head = "import os\n\nclass Outer:\n    class Inner:\n        def f(self):\n"
    labelled = (
        head + "            a = os.sep  # pragma: no mutate[truthiness]\n"
        "            return a\n"
    )
    key = mangle_function_name(name="f", class_name="Outer.Inner")
    keys = [
        mutmut_adapter._function_hashes(source)[key]
        for source in (
            head + "            a = os.sep\n            return a\n",
            labelled,
            head + "            a = os.sep\n"
            "            return a  # pragma: no mutate[truthiness]\n",
            head
            + "            a = os.sep  # pragma: no mutate\n            return a\n",
        )
    ]
    assert len(set(keys)) == 4
    assert mutmut_adapter._function_hashes("\n\n" + labelled)[key] == keys[1]


def test_pragma_rewriting_keeps_each_line_ending() -> None:
    source = "x = 1  # pragma: no mutate\r\ny = 2\r\n"
    directives = mutmut_adapter._directives("mod.py", source=source)
    assert mutmut_adapter._pragma_source(source, directives=directives, active={0}) == (
        "x = 1  # pragma: no mutate bare \r\ny = 2\r\n"
    )


def test_path_setup_forgets_the_adapter_and_every_parent_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(mutmut_adapter, "_NATIVE_SETUP_PATHS", lambda: None)
    # From the module's own name: the export ships it as ``codedoctor.*``.
    parts = mutmut_adapter.__name__.split(".")
    kept = [".".join(parts[:end]) for end in range(len(parts), 0, -1)]
    for name in kept:
        monkeypatch.setitem(sys.modules, name, sys.modules[name])
    # A parent already forgotten must not stop the walk.
    monkeypatch.delitem(sys.modules, kept.pop(1))

    mutmut_adapter._setup_source_paths()

    assert not [name for name in kept if name in sys.modules]


def test_generation_honors_coverage_selection_exclusion_and_configured_patterns(
    tmp_path: Path,
) -> None:
    source = "def f():\n    return 1\n"
    assert mutmut_adapter.mutate_file_contents("mod.py", source).mutant_names
    assert not mutmut_adapter.mutate_file_contents("mod.py", source, set()).mutant_names
    assert not mutmut_adapter.mutate_file_contents(
        "mod.py",
        source,
        None,
        {2},
    ).mutant_names
    assert not mutmut_adapter.create_mutations("mod.py", source, None, {2})[1]
    (tmp_path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["mod.py"]\n'
        'do_not_mutate_patterns = ["return 1"]\n',
    )
    configuration.reset_config()
    assert not mutmut_adapter.create_mutations("mod.py", source)[1]


def test_generation_names_its_file_in_a_pragma_error() -> None:
    with pytest.raises(
        ValueError,
        match=r"^pkg/mod\.py:2: invalid selective mutation pragma$",
    ):
        mutmut_adapter.mutate_file_contents(
            "pkg/mod.py",
            "def f():\n    return 1  # pragma: no mutate[truthiness\n",
        )


def test_usage_check_skips_unexamined_scopes_and_lists_every_unused_label() -> None:
    policy = mutmut_adapter._Policy(
        filename="mod.py",
        blanket_source="",
        scopes=(
            mutmut_adapter._Scope(
                line=1,
                labels=frozenset({"truthiness"}),
                lines=frozenset({1}),
            ),
            mutmut_adapter._Scope(
                line=3,
                labels=frozenset({"truthiness", "case-insensitive"}),
                lines=frozenset({3}),
            ),
        ),
    )
    with pytest.raises(
        ValueError,
        match=r"^mod\.py:3: unused mutation labels: case-insensitive, truthiness$",
    ):
        policy.check_usage(examined={3}, matched={})


def test_hashes_preserve_native_empty_and_accept_behavior() -> None:
    assert file_mutation.compute_function_hashes("x = 1\n") == {}
    assert file_mutation.compute_function_hashes("def invalid(") == {}
    assert (
        file_mutation.compute_function_hashes(
            "def f():\n    return 1\n",
            accept=lambda name: name == "x_missing",
        )
        == {}
    )


def test_reimport_preserves_native_generator_references() -> None:
    assert mutmut_adapter.__file__ is not None
    copied = cast(dict[str, object], runpy.run_path(mutmut_adapter.__file__))
    assert copied["_NATIVE_HASHES"] is mutmut_adapter._NATIVE_HASHES
    assert copied["_NATIVE_CREATE_FILE"] is mutmut_adapter._NATIVE_CREATE_FILE
    assert copied["_NATIVE_SETUP_PATHS"] is mutmut_adapter._NATIVE_SETUP_PATHS
    assert copied["_NATIVE_EXECUTE"] is mutmut_adapter._NATIVE_EXECUTE


def test_bootstrap_imports_generated_module_and_records_mutant_hits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [
        "bootstrap_probe",
        "bootstrap_probe.tools",
        "bootstrap_probe.tools.adapter",
    ]
    source = "def f():\n    return 1\n"
    for root in [tmp_path, tmp_path / "mutants"]:
        package = root / "bootstrap_probe/tools"
        package.mkdir(parents=True)
        (package.parent / "__init__.py").write_text("")
        (package / "__init__.py").write_text("")
        (package / "adapter.py").write_text(source)
    monkeypatch.syspath_prepend(str(tmp_path))
    before = importlib.import_module(names[-1])
    try:
        active_generator = file_mutation.create_mutations
        monkeypatch.setattr(mutmut_adapter, "__name__", names[-1])
        mutmut_adapter._setup_source_paths()
        generated = _generate(source)
        target = tmp_path / "mutants/bootstrap_probe/tools/adapter.py"
        target.write_text(generated.code)
        after = importlib.import_module(names[-1])
        assert after is not before
        assert after.__file__ == str(target)
        assert file_mutation.create_mutations is active_generator
        monkeypatch.setattr(state(), "_stats", set[str]())
        # Mutmut 3.10 reads both from its trampoline module, set as each run starts.
        monkeypatch.setattr(trampoline, "_mutant_under_test", "stats")
        monkeypatch.setattr(trampoline, "_dependency_tracking_depth", -1)
        function = cast(Callable[[], int], after.f)
        assert function() == 1
        assert state()._stats == {"bootstrap_probe.tools.adapter.x_f"}
        monkeypatch.setattr(
            trampoline,
            "_mutant_under_test",
            f"{names[-1]}.x_f__mutmut_1",
        )
        assert function() == 2
    finally:
        for name in reversed(names):
            sys.modules.pop(name, None)


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_selective_policy_preserves_native_newline_formats(newline: str) -> None:
    source = 'def f():\n    return "Cookie"  # pragma: no mutate[case-insensitive]\n'.replace(
        "\n",
        newline,
    )
    generated = mutmut_adapter.mutate_file_contents("mod.py", source)
    assert len(generated.mutant_names) == 1
    assert "XXCookieXX" in generated.code
    assert '"cookie"' not in generated.code


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
@pytest.mark.parametrize(
    "literal",
    [
        "x\u2028y\x0cz",
        *[
            f"x{separator}z"
            for separator in [
                "\v",
                "\f",
                "\x1c",
                "\x1d",
                "\x1e",
                "\x85",
                "\u2028",
                "\u2029",
            ]
        ],
    ],
)
def test_selective_policy_counts_only_python_physical_lines(
    literal: str,
    newline: str,
) -> None:
    source = f'S = "{literal}"\ndef f():\n    return "Cookie"  # pragma: no mutate[case-insensitive]\n'.replace(
        "\n",
        newline,
    )
    generated = mutmut_adapter.mutate_file_contents("mod.py", source)
    assert list(generated.mutant_names) == ["x_f__mutmut_1"]
    assert '"XXCookieXX"' in generated.code
    assert '"cookie"' not in generated.code
    assert '"COOKIE"' not in generated.code


@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ("False", "None"),
        ("0.0", "[]"),
        ("{}", "''"),
        ("()", "b''"),
        ("-0", "+0.0"),
        ("call(False)", "call(None)"),
        ("call(flag=False)", "call(flag=None)"),
    ],
)
def test_truthiness_accepts_only_falsy_literal_exchanges(
    original: str,
    mutant: str,
) -> None:
    source = "def f():\n    return "
    assert mutmut_adapter._structural_matches(
        ast.parse(source + original),
        mutant=ast.parse(source + mutant),
    ) == {"truthiness": {2}}


@pytest.mark.parametrize(
    ("original", "mutant"),
    [
        ("False", "True"),
        ("1", "2"),
        ("call()", "None"),
        ("[call()]", "[]"),
        ("value", "None"),
        ("value.attr", "None"),
        ("value[0]", "None"),
        ("False", "False"),
        ("{[1]}", "None"),
        ("{[]: 1}", "None"),
        ("call(False, 0)", "call(None, None)"),
        ("call(False)", "other(None)"),
        ("call(flag=False)", "call(other=None)"),
        ("call(False, value)", "call(value)"),
    ],
)
def test_truthiness_retains_nonliteral_truthy_and_nonlocal_changes(
    original: str,
    mutant: str,
) -> None:
    source = "def f(value):\n    return "
    assert (
        mutmut_adapter._structural_matches(
            ast.parse(source + original),
            mutant=ast.parse(source + mutant),
        )
        == {}
    )


def test_truthiness_does_not_match_an_unchanged_expression() -> None:
    expression = ast.parse("False", mode="eval").body
    assert mutmut_adapter._structural_matches(expression, mutant=expression) == {}


def test_truthiness_retains_optional_expression_removal() -> None:
    assert (
        mutmut_adapter._structural_matches(
            ast.parse("def f() -> bool:\n    return False\n"),
            mutant=ast.parse("def f():\n    return False\n"),
        )
        == {}
    )


def test_truthiness_filters_native_candidates_before_rendering() -> None:
    variants = _variants(
        _generate(
            "def f():\n    return call(False, 2)  # pragma: no mutate[truthiness]\n",
        ),
    )
    assert all("call(None, 2)" not in variant for variant in variants)
    assert any("call(True, 2)" in variant for variant in variants)
    assert any("call(False, 3)" in variant for variant in variants)


def test_nested_closing_marker_does_not_broaden_truthiness_scope() -> None:
    source = (
        "def f():\n"
        "    return (\n"
        "        outer(\n"
        "            inner(False),\n"
        "        )  # pragma: no mutate[truthiness]\n"
        "    )\n"
    )
    with pytest.raises(ValueError, match=r"unused.*truthiness"):
        _generate(source)


@pytest.mark.parametrize("argument", ["False", "flag=False"])
def test_call_closing_marker_keeps_direct_truthiness_scope(argument: str) -> None:
    source = (
        f"def f():\n    return call(\n        {argument},\n    )"
        "  # pragma: no mutate[truthiness]\n"
    )
    native = _variants(_generate(source.partition("  # pragma:")[0] + "\n"))
    variants = _variants(_generate(source))
    assert any("None," in variant for variant in native)
    assert all("None," not in variant for variant in variants)
    assert any("True," in variant for variant in variants)


def test_missing_candidate_metadata_never_filters() -> None:
    source = "def f():\n    return call(False)  # pragma: no mutate[truthiness]\n"
    wrapper = cst.MetadataWrapper(cst.parse_module(source))
    policy = mutmut_adapter._Policy.parse("mod.py", source=source)
    visitor = mutmut_adapter._SelectiveVisitor(
        policy=policy,
        module=wrapper.module,
        ignored=get_ignored_lines("mod.py", policy.blanket_source, wrapper),
        covered_lines=None,
    )
    with visitor.resolve(wrapper):
        assert not visitor._matches(
            file_mutation.Mutation(
                original_node=cst.Name("False"),
                mutated_node=cst.Name("None"),
                contained_by_top_level_function=None,
            ),
        )


@pytest.mark.parametrize("scope_line", [2, 4])
def test_outside_candidate_span_does_not_render(
    scope_line: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lines = ["def f():", '    first = "Bad"', "    number = 0", '    last = "Bad"']
    lines[scope_line - 1] += "  # pragma: no mutate[diagnostic-text]"
    source = "\n".join(lines) + "\n"
    wrapper = cst.MetadataWrapper(cst.parse_module(source))
    policy = mutmut_adapter._Policy.parse("mod.py", source=source)
    visitor = mutmut_adapter._SelectiveVisitor(
        policy=policy,
        module=wrapper.module,
        ignored=get_ignored_lines("mod.py", policy.blanket_source, wrapper),
        covered_lines=None,
    )
    function = wrapper.module.body[0]
    assert isinstance(function, cst.FunctionDef)
    assert isinstance(function.body, cst.IndentedBlock)
    statement = function.body.body[1]
    assert isinstance(statement, cst.SimpleStatementLine)
    assignment = statement.body[0]
    assert isinstance(assignment, cst.Assign)

    def reject_render(*nodes: object) -> None:
        pytest.fail(f"Rendered outside candidate span: {nodes}")

    monkeypatch.setattr(file_mutation, "deep_replace", reject_render)
    with visitor.resolve(wrapper):
        assert not visitor._matches(
            file_mutation.Mutation(
                original_node=assignment,
                mutated_node=assignment.with_changes(value=cst.Name("None")),
                contained_by_top_level_function=function,
            ),
        )


def _run_probe(
    pytester: pytest.Pytester,
    monkeypatch: pytest.MonkeyPatch,
    *arguments: str,
) -> int:
    """Run ``probe_test.py`` in process through the adapted runner."""
    (pytester.path / "pyproject.toml").write_text(
        '[tool.mutmut]\nsource_paths = ["mod.py"]\n',
    )
    configuration.reset_config()
    monkeypatch.chdir(pytester.path)
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setattr(tempfile, "tempdir", str(pytester.path))
    return PytestRunner().execute_pytest(
        ["-q", "-p", "no:cacheprovider", *arguments, "probe_test.py"],
        plugins=[_NoUnconfigureCollection()],
    )


def _install(root: Path, *, name: str, group: str) -> None:
    """Write the metadata of an installed package with one entry point."""
    folder = root / f"{name}-1.dist-info"
    folder.mkdir()
    (folder / "METADATA").write_text(f"Name: {name}\nVersion: 1\n")
    (folder / "entry_points.txt").write_text(f"[{group}]\nx = {name}:sep\n")
    # One absent file, which a listing leaves out.
    (folder / "RECORD").write_text(f"{name}:sep,,\n")


class _NoUnconfigureCollection:
    """Skip the inner run's full collections at unconfigure, as pytester's runs do.

    In process, the inner config's unraisable plugin collects this process's
    whole heap twice.
    """

    def pytest_configure(self, config: pytest.Config) -> None:
        """Set the inner run's unraisable collection passes to none."""
        config.stash[gc_collect_iterations_key] = 0


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
