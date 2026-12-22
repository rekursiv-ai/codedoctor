"""Tests for the package rename tool's operator-facing warnings."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast
from unittest.mock import Mock

import argparse
import shutil
import subprocess
import sys

import pytest

from codedoctor.dubthee import dubthee
from codedoctor.dubthee.dubthee import (
    _add_arguments,
    _files,
    _git_tracked,
    _has_python_shebang,
    _in_sessions,
    _move,
    _parent_import_pattern,
    adjust_parents,
    find_stragglers,
    git_root,
    parents_sites,
    rename_pkg,
    rewrite_cfg,
    rewrite_py,
    scope_warning,
    update_symlinks,
)


if TYPE_CHECKING:
    from codedoctor.dubthee.dubthee import Flags
    from codedoctor.lib.files.grep import Query


def _init_git_repo(root: Path, tracked_name: str | None = None) -> str:
    git = shutil.which("git")
    assert git is not None
    subprocess.run(  # noqa: S603 -- fixed git argv in a temporary repo.
        (git, "init", "-q", str(root)),
        check=True,
    )
    if tracked_name is not None:
        subprocess.run(  # noqa: S603 -- fixed git argv in a temporary repo.
            (git, "-C", str(root), "add", tracked_name),
            check=True,
        )
    return git


def test_scope_warning_fires_when_root_is_the_source_package(tmp_path: Path) -> None:
    """Defaulting --root to the package hides it from external consumers.

    The default scope is the source package dir, so every consumer outside it
    keeps importing the old path and the break surfaces later as an
    ImportError. The tool has to say so; an operator cannot infer it from a
    file list that looks plausible.
    """
    package = tmp_path / "loop" / "util" / "antic"
    package.mkdir(parents=True)

    warning = scope_warning(root=package, source="loop.util.antic", repo=tmp_path)

    assert warning
    assert "--root" in warning


def test_scope_warning_is_silent_when_root_is_the_repo(tmp_path: Path) -> None:
    """Repo-wide scope is the correct usage and must not nag."""
    package = tmp_path / "loop" / "util" / "antic"
    package.mkdir(parents=True)

    assert not scope_warning(root=tmp_path, source="loop.util.antic", repo=tmp_path)


def test_parents_sites_reports_depth_sensitive_paths(tmp_path: Path) -> None:
    """``.parents[N]`` needs a human when the move changes directory depth.

    No rewrite can decide this: a repo-root computation needs N adjusted, a
    within-package one does not. Reporting the sites is the whole value.
    """
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text("ROOT = Path(__file__).resolve().parents[3]\n")
    (package / "b.py").write_text("HERE = Path(__file__).parent\n")

    sites = parents_sites(package)

    assert len(sites) == 1
    assert "a.py:1" in sites[0]
    assert "parents[3]" in sites[0]


def test_adjust_parents_shifts_only_targets_outside_the_package(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A file-anchored index past the package root moves with the depth change."""
    package = tmp_path / "loop" / "pkg" / "fam" / "alpha"
    (package / "sub").mkdir(parents=True)
    source = package / "sub" / "b.py"
    source.write_text(
        "_CWD: Final = Path(__file__).resolve().parent\n"
        "_SELF = _CWD.parents[0]\n"
        "_ROOT = _CWD.parents[3]\n"
        "_FILE_SELF = Path(__file__).resolve().parents[1]\n"
        "_FILE_ROOT = Path(__file__).resolve().parents[4]\n"
        "_OTHER = other.parents[3]\n",
    )

    assert (
        adjust_parents(package, [Path("sub/b.py")], 1, dry_run=False, report=sys.stdout)
        == 2
    )

    assert source.read_text() == (
        "_CWD: Final = Path(__file__).resolve().parent\n"
        "_SELF = _CWD.parents[0]\n"
        "_ROOT = _CWD.parents[4]\n"
        "_FILE_SELF = Path(__file__).resolve().parents[1]\n"
        "_FILE_ROOT = Path(__file__).resolve().parents[5]\n"
        "_OTHER = other.parents[3]\n"
    )
    assert capsys.readouterr().out == "  sub/b.py: 2 line(s)\n"


def test_adjust_parents_shifts_by_the_depth_change(tmp_path: Path) -> None:
    """Two levels deeper shifts by two; an index exactly at the edge shifts."""
    package = tmp_path / "alpha"
    package.mkdir()
    source = package / "a.py"
    source.write_text(
        "_CWD = Path(__file__).resolve().parent\n"
        "EDGE = _CWD.parents[0]\n"
        "FILE_EDGE = Path(__file__).parents[1]\n"
        "FILE_SELF = Path(__file__).parents[0]\n",
    )

    assert (
        adjust_parents(package, [Path("a.py")], 2, dry_run=False, report=sys.stdout)
        == 2
    )

    assert source.read_text() == (
        "_CWD = Path(__file__).resolve().parent\n"
        "EDGE = _CWD.parents[2]\n"
        "FILE_EDGE = Path(__file__).parents[3]\n"
        "FILE_SELF = Path(__file__).parents[0]\n"
    )


def test_adjust_parents_counts_across_files(tmp_path: Path) -> None:
    package = tmp_path / "alpha"
    package.mkdir()
    for name in ("a.py", "b.py"):
        (package / name).write_text("R = Path(__file__).parents[1]\n")

    assert (
        adjust_parents(
            package,
            [Path("a.py"), Path("b.py")],
            1,
            False,
            report=sys.stdout,
        )
        == 2
    )


def test_adjust_parents_reads_a_module_qualified_path(tmp_path: Path) -> None:
    package = tmp_path / "alpha"
    package.mkdir()
    source = package / "a.py"
    source.write_text(
        "_CWD: Final = pathlib.Path(__file__).resolve().parent\n"
        "R = _CWD.parents[2]\n"
        "F = pathlib.Path(__file__).resolve().parents[2]\n",
    )

    assert (
        adjust_parents(package, [Path("a.py")], 1, dry_run=False, report=sys.stdout)
        == 2
    )

    assert source.read_text() == (
        "_CWD: Final = pathlib.Path(__file__).resolve().parent\n"
        "R = _CWD.parents[3]\n"
        "F = pathlib.Path(__file__).resolve().parents[3]\n"
    )


def test_adjust_parents_leaves_a_differently_defined_cwd(tmp_path: Path) -> None:
    """``_CWD`` is only the file's directory when it is defined so."""
    package = tmp_path / "alpha"
    package.mkdir()
    source = package / "a.py"
    text = "_CWD = Path.cwd()\n_ROOT = _CWD.parents[3]\n"
    source.write_text(text)

    assert (
        adjust_parents(package, [Path("a.py")], 1, dry_run=False, report=sys.stdout)
        == 0
    )
    assert source.read_text() == text


def test_adjust_parents_dry_run_counts_without_writing(tmp_path: Path) -> None:
    package = tmp_path / "alpha"
    package.mkdir()
    source = package / "a.py"
    text = "_CWD: Final = Path(__file__).resolve().parent\nR = _CWD.parents[2]\n"
    source.write_text(text)

    assert (
        adjust_parents(package, [Path("a.py")], 1, dry_run=True, report=sys.stdout) == 1
    )
    assert source.read_text() == text


def test_parents_sites_is_empty_without_depth_math(tmp_path: Path) -> None:
    """A package that never indexes parents produces no review items."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text("X = 1\n")

    assert parents_sites(package) == []


@pytest.mark.parametrize("depth_changed", [True, False])
def test_parents_sites_scans_only_the_moved_tree(
    tmp_path: Path,
    depth_changed: bool,
) -> None:
    """Sites outside the moved package are somebody else's problem."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "a.py").write_text("ROOT = Path(__file__).parents[2]\n")
    outside = tmp_path / "other"
    outside.mkdir()
    (outside / "b.py").write_text("ROOT = Path(__file__).parents[9]\n")
    del depth_changed

    sites = parents_sites(package)

    assert len(sites) == 1
    assert "b.py" not in sites[0]


def test_rewrite_py_prefilters_shebangs_and_sessions(tmp_path: Path) -> None:
    """Python rewrites include extensionless shebangs but exclude sessions."""
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    source = tmp_path / "module.py"
    source.write_text("from loop.old import value\n")
    script = tmp_path / "script"
    script.write_text("#!/usr/bin/env python\nvalue = 'loop.old'\n")
    ignored = tmp_path / "ignored.py"
    ignored.write_text("value = 'loop.old'\n")
    session = tmp_path / ".sagent" / "sessions" / "old.py"
    session.parent.mkdir(parents=True)
    session.write_text("value = 'loop.old'\n")

    post_rewrite: dict[Path, str] = {}
    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        True,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 1)

    assert set(post_rewrite) == {source, script}
    assert source.read_text() == "from loop.old import value\n"
    assert script.read_text() == "#!/usr/bin/env python\nvalue = 'loop.old'\n"


def test_rewrite_cfg_scans_all_text_files_and_excludes_python_and_sessions(
    tmp_path: Path,
) -> None:
    """Non-Python rewrites include every text file except session history."""
    names = (
        "script",
        "service.service",
        "app.ts",
        "app.tsx",
        "site.css",
        "settings.example",
        "settings.conf",
        "settings.toml",
    )
    paths = [tmp_path / name for name in names]
    for path in paths:
        path.write_text("name = 'loop.old'\n")
    python = tmp_path / "notes.py"
    python.write_text("name = 'loop.old'\n")
    binary = tmp_path / "binary.bin"
    binary.write_bytes(bytes((0xFF, 0xFE)) + b" loop.old")
    session = tmp_path / ".sagent" / "sessions" / "old.toml"
    session.parent.mkdir(parents=True)
    session.write_text("name = 'loop.old'\n")

    post_rewrite: dict[Path, str] = {}
    assert rewrite_cfg(
        tmp_path,
        "loop.old",
        "loop.new",
        True,
        post_rewrite,
        report=sys.stdout,
    ) == len(paths)
    assert set(post_rewrite) == set(paths)
    assert python not in post_rewrite
    assert binary not in post_rewrite
    assert session not in post_rewrite


def test_rewrite_cfg_prefilters_python_and_sessions(tmp_path: Path) -> None:
    """The non-Python pass excludes Python source and session history."""
    (tmp_path / ".git").mkdir()
    config = tmp_path / "settings.toml"
    config.write_text("name = 'loop.old'\n")
    ignored = tmp_path / "notes.py"
    ignored.write_text("name = 'loop.old'\n")
    session = tmp_path / ".sagent" / "sessions" / "old.toml"
    session.parent.mkdir(parents=True)
    session.write_text("name = 'loop.old'\n")

    post_rewrite: dict[Path, str] = {}
    assert (
        rewrite_cfg(
            tmp_path,
            "loop.old",
            "loop.new",
            True,
            post_rewrite,
            report=sys.stdout,
        )
        == 1
    )
    assert set(post_rewrite) == {config}


def test_find_stragglers_uses_dry_run_text(tmp_path: Path) -> None:
    """Straggler reports inspect pending text, not stale disk contents."""
    pending = tmp_path / "pending.py"
    pending.write_text("new reference\n")
    post_rewrite = {pending: "still loop.old\n"}

    assert find_stragglers(tmp_path, "loop.old", post_rewrite) == [
        "pending.py:1: still loop.old",
    ]


def test_path_rewrite_accepts_absolute_repo_prefix_not_word_prefix(
    tmp_path: Path,
) -> None:
    """Slash paths rewrite after a slash but not after a word character."""
    source = tmp_path / "paths.conf"
    source.write_text(
        "absolute = ~/src/loop/pkg/alpha/x\n"
        "similar = myloop/pkg/alpha/x\n"
        "experimental = loop/labs/pkg/alpha/x\n",
    )
    post_rewrite: dict[Path, str] = {}

    assert (
        rewrite_cfg(
            tmp_path,
            "loop.pkg.alpha",
            "loop.pkg.fam.alpha",
            True,
            post_rewrite,
            report=sys.stdout,
        )
        == 1
    )
    assert post_rewrite[source] == (
        "absolute = ~/src/loop/pkg/fam/alpha/x\n"
        "similar = myloop/pkg/alpha/x\n"
        "experimental = loop/labs/pkg/alpha/x\n"
    )


@pytest.mark.parametrize("name", ["paths.sh", "paths.py"])
def test_escaped_and_segment_spellings_rewrite(tmp_path: Path, name: str) -> None:
    """A regex-escaped name and a quoted path join name the package too."""
    source = tmp_path / name
    source.write_text(
        "pgrep -f 'loop\\.pkg\\.alpha'\n"
        'ui = root / "loop" / "pkg" / "alpha" / "ui"\n'
        "parts = ['loop', 'pkg', 'alpha']\n"
        'other = "loop" / "pkg" / "alphabet"\n',
    )
    post_rewrite: dict[Path, str] = {}

    if name.endswith(".py"):
        rewrite_py(
            tmp_path,
            "loop.pkg.alpha",
            "loop.pkg.fam.alpha",
            True,
            post_rewrite,
            report=sys.stdout,
        )
    else:
        rewrite_cfg(
            tmp_path,
            "loop.pkg.alpha",
            "loop.pkg.fam.alpha",
            True,
            post_rewrite,
            report=sys.stdout,
        )

    assert post_rewrite[source] == (
        "pgrep -f 'loop\\.pkg\\.fam\\.alpha'\n"
        'ui = root / "loop" / "pkg" / "fam" / "alpha" / "ui"\n'
        "parts = ['loop', 'pkg', 'fam', 'alpha']\n"
        'other = "loop" / "pkg" / "alphabet"\n'
    )


def test_find_stragglers_reports_escaped_and_segment_spellings(tmp_path: Path) -> None:
    """The straggler scan sees every spelling the rewrite handles."""
    (tmp_path / "a.sh").write_text("pgrep -f 'loop\\.pkg\\.alpha'\n")
    (tmp_path / "b.py").write_text('ui = "loop" / "pkg" / "alpha"\n')

    assert find_stragglers(tmp_path, "loop.pkg.alpha", {}) == [
        "a.sh:1: pgrep -f 'loop\\.pkg\\.alpha'",
        'b.py:1: ui = "loop" / "pkg" / "alpha"',
    ]


def test_find_stragglers_scans_extensionless_and_other_text_paths(
    tmp_path: Path,
) -> None:
    """Straggler scan uses the same all-text coverage as config rewrites."""
    paths = [tmp_path / name for name in ("script", "unit.service", "app.ts")]
    for path in paths:
        path.write_text("loop.old\n")

    assert find_stragglers(tmp_path, "loop.old", {}) == [
        "app.ts:1: loop.old",
        "script:1: loop.old",
        "unit.service:1: loop.old",
    ]


def test_has_python_shebang_requires_the_complete_first_line(tmp_path: Path) -> None:
    """The bounded read must still see a shebang's complete interpreter name."""
    short = tmp_path / "short"
    short.write_bytes(b"#!/usr/bin/env python\n")
    boundary_257 = tmp_path / "boundary-257"
    boundary_257.write_bytes(b"#!" + b"x" * 249 + b"python\n")
    boundary_unbounded = tmp_path / "boundary-unbounded"
    boundary_unbounded.write_bytes(b"#!" + b"x" * 254 + b"python\n")
    not_shebang = tmp_path / "not-shebang"
    not_shebang.write_bytes(b"text python\n")

    assert _has_python_shebang(short)
    assert not _has_python_shebang(boundary_257)
    assert not _has_python_shebang(boundary_unbounded)
    assert not _has_python_shebang(not_shebang)
    assert not _has_python_shebang(tmp_path / "missing")


def test_parent_import_pattern_matches_the_leaf_as_a_name_in_any_list() -> None:
    """The leaf matches as a whole name, alone, listed, aliased or parenthesised."""
    pattern = _parent_import_pattern("loop.pkg.old")
    assert pattern is not None
    assert pattern.search("from loop.pkg import old")
    assert pattern.search("  from loop.pkg import other, old as alias")
    assert pattern.search("from loop.pkg import (\n    other,\n    old,\n)")
    assert not pattern.search("from loop.pkg import older")
    assert not pattern.search("from loop.pkg import other  # old")
    assert not pattern.search("from loop.pkg import (other)\nold = 1")
    assert not pattern.search("from loop.other import old")
    assert not pattern.search("from loop.pkg.old import old")
    assert not pattern.search("from xloop.pkg import old")
    assert _parent_import_pattern("old") is None


def test_parents_sites_filters_non_python_files(tmp_path: Path) -> None:
    """Only Python source files belong in the depth-review report."""
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "source.py").write_text("ROOT = Path(__file__).parents[2]\n")
    (package / "notes.txt").write_text("ROOT = Path(__file__).parents[9]\n")

    assert parents_sites(package) == [
        f"{package / 'source.py'}:1: ROOT = Path(__file__).parents[2]",
    ]


def test_rewrite_py_counts_and_writes_each_replacement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Python rewrites update imports, dotted strings, and slash paths."""
    source = tmp_path / "module.py"
    source.write_text(
        "from loop.old import value\n"
        "import loop.old\n"
        "path = 'loop/old'\n"
        "name = 'loop.old'\n",
    )
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (2, 2)
    assert source.read_text() == (
        "from loop.new import value\n"
        "import loop.new\n"
        "path = 'loop/new'\n"
        "name = 'loop.new'\n"
    )
    assert post_rewrite[source] == source.read_text()
    assert capsys.readouterr().out.splitlines() == [
        "  module.py:1: from loop.old import value",
        "    -> from loop.new import value",
        "  module.py:2: import loop.old",
        "    -> import loop.new",
        "  module.py:3: path = 'loop/old'",
        "    -> path = 'loop/new'",
        "  module.py:4: name = 'loop.old'",
        "    -> name = 'loop.new'",
    ]


def test_rewrite_py_renames_a_leaf_imported_from_its_parent_and_its_uses(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``from <parent> import <leaf>`` holds no dotted path, yet names the module."""
    source = tmp_path / "module.py"
    source.write_text(
        "from loop.pkg import alpha, other\n"
        "\n"
        "alpha.run(other)\n"
        "value = alpha.VALUE + len('alpha') + other.alpha\n",
    )
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.pkg.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 2)
    assert source.read_text() == (
        "from loop.pkg import beta, other\n"
        "\n"
        "beta.run(other)\n"
        "value = beta.VALUE + len('alpha') + other.alpha\n"
    )
    assert post_rewrite[source] == source.read_text()
    assert capsys.readouterr().out.splitlines() == [
        "  module.py:1: from loop.pkg import alpha, other",
        "    -> from loop.pkg import beta, other",
        "  module.py:3: alpha.run(other)",
        "    -> beta.run(other)",
        "  module.py:4: value = alpha.VALUE + len('alpha') + other.alpha",
        "    -> value = beta.VALUE + len('alpha') + other.alpha",
    ]


def test_rewrite_py_leaves_siblings_in_the_parent_a_moved_leaf_leaves(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = tmp_path / "module.py"
    source.write_text("from loop.pkg import other, alpha\n\nalpha.run(other)\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.util.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 1)
    assert source.read_text() == (
        "from loop.pkg import other\nfrom loop.util import beta\n\nbeta.run(other)\n"
    )
    assert capsys.readouterr().out.splitlines() == [
        "  module.py:1: from loop.pkg import other, alpha",
        "    -> from loop.pkg import other",
        "    -> from loop.util import beta",
        "  module.py:3: alpha.run(other)",
        "    -> beta.run(other)",
    ]


def test_rewrite_py_splits_an_import_after_other_code_with_a_semicolon(
    tmp_path: Path,
) -> None:
    source = tmp_path / "module.py"
    source.write_text("y = 1; from loop.pkg import other, alpha\nalpha\n")
    post_rewrite: dict[Path, str] = {}

    rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.util.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    )

    assert source.read_text() == (
        "y = 1; from loop.pkg import other; from loop.util import beta\nbeta\n"
    )


def test_rewrite_py_moves_an_unchanged_leaf_whatever_else_binds_its_name(
    tmp_path: Path,
) -> None:
    """A leaf that keeps its name keeps its uses, so other bindings are no risk."""
    source = tmp_path / "module.py"
    source.write_text(
        "from loop.pkg import alpha\n\ndef run(alpha):\n    return alpha\n",
    )
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.util.alpha",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 0)
    assert source.read_text() == (
        "from loop.util import alpha\n\ndef run(alpha):\n    return alpha\n"
    )


def test_rewrite_py_cannot_import_a_leaf_moved_to_the_top_level_from_a_parent(
    tmp_path: Path,
) -> None:
    source = tmp_path / "module.py"
    source.write_text("from loop.pkg import alpha\n\nalpha.run()\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "alpha",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (0, 0)
    assert find_stragglers(tmp_path, "loop.pkg.alpha", post_rewrite) == [
        "module.py:1: from loop.pkg import alpha",
    ]


def test_rewrite_py_rewrites_a_parenthesised_aliased_import_where_it_stands(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The alias keeps its uses; the split statements keep the block's indent."""
    source = tmp_path / "module.py"
    source.write_text(
        "def load():\n"
        "    from loop.pkg import (\n"
        "        alpha as a,\n"
        "        other,\n"
        "    )\n"
        "    return a, other  # alpha\n",
    )
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.util.beta",
        True,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 0)
    assert post_rewrite[source] == (
        "def load():\n"
        "    from loop.pkg import other\n"
        "    from loop.util import beta as a\n"
        "    return a, other  # alpha\n"
    )
    assert "loop.util" not in source.read_text()
    assert capsys.readouterr().out.splitlines() == [
        "  module.py:2: from loop.pkg import (",
        "    -> from loop.pkg import other",
        "  module.py:3: alpha as a,",
        "    -> from loop.util import beta as a",
        "  module.py:4: other,",
        "  module.py:5: )",
    ]


@pytest.mark.parametrize(
    "binding",
    [
        "def run(alpha):\n    return alpha\n",
        "alpha = alpha.copy()\n",
        "beta = 1\n",
        "from loop.other import alpha\n",
    ],
    ids=["argument", "assignment", "new-name-taken", "second-import"],
)
def test_rewrite_py_leaves_an_ambiguous_leaf_for_the_straggler_report(
    tmp_path: Path,
    binding: str,
) -> None:
    """A leaf bound twice, or a new name already taken, cannot be renamed safely."""
    source = tmp_path / "module.py"
    text = f"from loop.pkg import alpha\n\nalpha.run()\n{binding}"
    source.write_text(text)
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.pkg.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (0, 0)
    assert source.read_text() == text
    assert find_stragglers(tmp_path, "loop.pkg.alpha", post_rewrite)[0] == (
        "module.py:1: from loop.pkg import alpha"
    )


def test_rewrite_py_ignores_other_modules_relative_imports_and_broken_files(
    tmp_path: Path,
) -> None:
    clean = tmp_path / "clean.py"
    clean_text = (
        "from . import alpha\n"
        "from loop.pkg import alphabet\n"
        "from loop.pkgs import alpha as other\n"
        "from loop import pkg\n"
        "alpha.run(alphabet, other, pkg)\n"
    )
    clean.write_text(clean_text)
    broken = tmp_path / "broken.py"
    broken.write_text("from loop.pkg import alpha\nvalue = (\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.pkg.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (0, 0)
    assert clean.read_text() == clean_text
    assert broken.read_text() == "from loop.pkg import alpha\nvalue = (\n"


def test_rewrite_py_keeps_text_around_the_import_statement(tmp_path: Path) -> None:
    """Only the statement's own span changes, on lines holding other code.

    The ``é`` before it is two UTF-8 bytes: ast columns count bytes, not characters.
    """
    source = tmp_path / "module.py"
    source.write_text("y = 'é'; from loop.pkg import alpha; x = 1  # note\nalpha\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.pkg.alpha",
        "loop.pkg.beta",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 1)
    assert source.read_text() == (
        "y = 'é'; from loop.pkg import beta; x = 1  # note\nbeta\n"
    )


def test_rewrite_cfg_counts_and_writes_each_replacement(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Config rewrites update dotted and slash references on every matching line."""
    config = tmp_path / "settings.toml"
    config.write_text("one = 'loop.old'\ntwo = 'loop/old'\n")
    post_rewrite: dict[Path, str] = {}

    assert (
        rewrite_cfg(
            tmp_path,
            "loop.old",
            "loop.new",
            False,
            post_rewrite,
            report=sys.stdout,
        )
        == 2
    )
    assert config.read_text() == "one = 'loop.new'\ntwo = 'loop/new'\n"
    assert post_rewrite[config] == config.read_text()
    assert capsys.readouterr().out.splitlines() == [
        "  settings.toml:1: one = 'loop.old'",
        "    -> one = 'loop.new'",
        "  settings.toml:2: two = 'loop/old'",
        "    -> two = 'loop/new'",
    ]


def test_find_stragglers_checks_disk_and_collapsed_submodule_imports(
    tmp_path: Path,
) -> None:
    """Straggler scans cover supported suffixes but exclude sessions and other files."""
    (tmp_path / "plain.py").write_text("old loop.new.old\n")
    (tmp_path / "import.py").write_text("from loop.new import old\n")
    (tmp_path / "config.toml").write_text("name = 'loop.new.old'\n")
    (tmp_path / "ignored.bin").write_text("loop.new.old\n")
    session = tmp_path / ".sagent" / "sessions" / "history.py"
    session.parent.mkdir(parents=True)
    session.write_text("loop.new.old\n")
    pending = tmp_path / "pending.md"
    pending.write_text("clean\n")
    outside = tmp_path.parent / "outside.md"
    outside.write_text("loop.new.old\n")

    hits = find_stragglers(
        tmp_path,
        "loop.new.old",
        {pending: "still loop.new.old\n", outside: "outside loop.new.old\n"},
    )

    assert hits == [
        "config.toml:1: name = 'loop.new.old'",
        "ignored.bin:1: loop.new.old",
        "import.py:1: from loop.new import old",
        "pending.md:1: still loop.new.old",
        "plain.py:1: old loop.new.old",
    ]


def test_find_stragglers_default_new_only_matches_the_old_name(tmp_path: Path) -> None:
    """Without a destination, straggler scanning still reports ordinary references."""
    source = tmp_path / "source.py"
    source.write_text("loop.old\nfrom XXXX import old\n")

    assert find_stragglers(tmp_path, "loop.old", {}) == ["source.py:1: loop.old"]


def test_rewrite_passes_continue_after_nonmatching_candidates(tmp_path: Path) -> None:
    """A non-Python candidate must not prevent later Python rewrites."""
    (tmp_path / "a").write_text("loop.old\n")
    (tmp_path / "a.txt").write_text("loop.old\n")
    source = tmp_path / "b.py"
    source.write_text("name = 'loop.old'\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (0, 1)
    assert source.read_text() == "name = 'loop.new'\n"
    assert set(post_rewrite) == {source}


def test_rewrite_dry_run_preserves_disk_and_records_pending_text(
    tmp_path: Path,
) -> None:
    """Dry runs report rewritten content without changing files."""
    source = tmp_path / "source.py"
    original = "from loop.old import value\n"
    source.write_text(original)
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        True,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 0)
    assert source.read_text() == original
    assert post_rewrite[source] == "from loop.new import value\n"


def test_rewrite_cfg_continues_after_unreadable_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable config does not stop later files from being rewritten."""
    first = tmp_path / "a.toml"
    second = tmp_path / "b.toml"
    first.write_text("name = 'loop.old'\n")
    second.write_text("name = 'loop.old'\n")
    first_content = first.read_text()
    original_read_text = Path.read_text

    def read_text(path: Path) -> str:
        if path == first:
            raise OSError("unreadable")
        return original_read_text(path)

    monkeypatch.setattr(Path, "read_text", read_text)
    post_rewrite: dict[Path, str] = {}

    assert (
        rewrite_cfg(
            tmp_path,
            "loop.old",
            "loop.new",
            False,
            post_rewrite,
            report=sys.stdout,
        )
        == 1
    )
    assert first_content == "name = 'loop.old'\n"
    assert second.read_text() == "name = 'loop.new'\n"
    assert set(post_rewrite) == {second}


def test_rewrite_py_continues_after_unreadable_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable Python file does not stop later files from being rewritten."""
    first = tmp_path / "a.py"
    second = tmp_path / "b.py"
    first.write_text("name = 'loop.old'\n")
    second.write_text("name = 'loop.old'\n")
    first_content = first.read_text()
    original_read_text = Path.read_text

    def read_text(path: Path) -> str:
        if path == first:
            raise OSError("unreadable")
        return original_read_text(path)

    monkeypatch.setattr(Path, "read_text", read_text)
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (0, 1)
    assert first_content == "name = 'loop.old'\n"
    assert second.read_text() == "name = 'loop.new'\n"
    assert set(post_rewrite) == {second}


def test_find_stragglers_reports_every_matching_line(tmp_path: Path) -> None:
    """Every matching line is reported with its original line number."""
    source = tmp_path / "source.md"
    source.write_text("loop.old\nclean\nloop.old again\n")

    assert find_stragglers(tmp_path, "loop.old", {}) == [
        "source.md:1: loop.old",
        "source.md:3: loop.old again",
    ]


def test_parents_sites_passes_python_content_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Depth scans request recursive Python files and content rows."""
    queries: list[Query] = []

    def fake_grep(package: Path, query: Query) -> list[str]:
        assert package == tmp_path
        queries.append(query)
        return [f"{tmp_path / 'source.py'}:2: ROOT = parents[2]"]

    monkeypatch.setattr(dubthee, "grep", fake_grep)

    assert parents_sites(tmp_path) == [f"{tmp_path / 'source.py'}:2: ROOT = parents[2]"]
    assert len(queries) == 1
    query = queries[0]
    assert query.glob == "*.py"
    assert query.output_mode == "content"


def test_parents_sites_preserves_colons_in_source_lines(tmp_path: Path) -> None:
    """The first two colons delimit path and line number only."""
    package = tmp_path / "pkg"
    package.mkdir()
    source = package / "source.py"
    source.write_text("ROOT = Path(__file__).parents[2]  # drive: C:\n")

    assert parents_sites(package) == [
        f"{source}:1: ROOT = Path(__file__).parents[2]  # drive: C:",
    ]


def test_find_stragglers_finds_a_parent_import_only_on_disk(tmp_path: Path) -> None:
    """A parent import is a candidate without ordinary old-name text."""
    source = tmp_path / "source.py"
    source.write_text("from loop.new import leaf\n")

    assert find_stragglers(tmp_path, "loop.new.leaf", {}) == [
        "source.py:1: from loop.new import leaf",
    ]


def test_find_stragglers_reports_ordinary_and_parent_imports(tmp_path: Path) -> None:
    """All-text scanning reports both, each once, a line naming both included."""
    source = tmp_path / "extensionless"
    source.write_text(
        "loop.new.leaf\n"
        "from loop.new import leaf\n"
        "from loop.new import leaf  # was loop.new.leaf\n",
    )

    assert find_stragglers(tmp_path, "loop.new.leaf", {}) == [
        "extensionless:1: loop.new.leaf",
        "extensionless:2: from loop.new import leaf",
        "extensionless:3: from loop.new import leaf  # was loop.new.leaf",
    ]


def test_find_stragglers_reports_a_parenthesised_parent_import_at_its_start(
    tmp_path: Path,
) -> None:
    """The leaf's own line holds no ``from``; the statement's first line is reported."""
    (tmp_path / "plain.py").write_text("loop.new.old\n")
    (tmp_path / "wrapped.py").write_text(
        "import os\nfrom loop.new import (\n    other,\n    old,\n)\n",
    )

    assert find_stragglers(tmp_path, "loop.new.old", {}) == [
        "plain.py:1: loop.new.old",
        "wrapped.py:2: from loop.new import (",
    ]


def test_find_stragglers_excludes_pending_session_paths(tmp_path: Path) -> None:
    """Pending session transcripts are excluded like on-disk sessions."""
    visible = tmp_path / "visible.md"
    visible.write_text("clean\n")
    pending = tmp_path / "nested" / ".sagent" / "sessions" / "history.md"
    pending.parent.mkdir(parents=True)

    assert find_stragglers(
        tmp_path,
        "loop.old",
        {visible: "loop.old\n", pending: "loop.old\n"},
    ) == ["visible.md:1: loop.old"]


def test_find_stragglers_continues_after_unreadable_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unreadable straggler candidate does not hide later files."""
    first = tmp_path / "a.md"
    second = tmp_path / "b.md"
    first.write_text("loop.old\n")
    second.write_text("loop.old\n")
    original_read_text = Path.read_text

    def read_text(path: Path) -> str:
        if path == first:
            raise OSError("unreadable")
        return original_read_text(path)

    monkeypatch.setattr(Path, "read_text", read_text)

    assert find_stragglers(tmp_path, "loop.old", {}) == ["b.md:1: loop.old"]


def test_find_stragglers_reads_the_parent_import_from_the_old_path_alone(
    tmp_path: Path,
) -> None:
    """``from <parent> import <leaf>`` names the old module whatever the destination."""
    (tmp_path / "source.py").write_text("from loop.old import child\n")
    (tmp_path / "parent.py").write_text("from XXXX import old\n")

    assert find_stragglers(tmp_path, "loop.old", {}) == [
        "source.py:1: from loop.old import child",
    ]
    assert find_stragglers(tmp_path, "XXXX.old", {}) == [
        "parent.py:1: from XXXX import old",
    ]


def test_rewrite_cfg_does_not_write_untouched_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A grep candidate without a bounded match remains untouched."""
    untouched = tmp_path / "a.toml"
    changed = tmp_path / "b.toml"
    untouched.write_text("name = 'loop.oldish'\n")
    changed.write_text("name = 'loop.old'\n")
    original_write_text = Path.write_text
    writes: list[Path] = []

    def write_text(path: Path, data: str) -> int:
        writes.append(path)
        return original_write_text(path, data)

    monkeypatch.setattr(Path, "write_text", write_text)
    post_rewrite: dict[Path, str] = {}

    assert (
        rewrite_cfg(
            tmp_path,
            "loop.old",
            "loop.new",
            False,
            post_rewrite,
            report=sys.stdout,
        )
        == 1
    )
    assert writes == [changed]


def test_rewrite_py_import_branch_sets_write_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Import rewrites write changed source when not a dry run."""
    source = tmp_path / "source.py"
    source.write_text("from loop.old import value\n")
    original_write_text = Path.write_text
    writes: list[Path] = []

    def write_text(path: Path, data: str) -> int:
        writes.append(path)
        return original_write_text(path, data)

    monkeypatch.setattr(Path, "write_text", write_text)
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 0)
    assert writes == [source]
    assert source.read_text() == "from loop.new import value\n"


def test_rewrite_py_dry_run_does_not_write_import_branch(tmp_path: Path) -> None:
    """Dry-run import rewrites leave the source file unchanged."""
    source = tmp_path / "source.py"
    source.write_text("from loop.old import value\n")
    post_rewrite: dict[Path, str] = {}

    assert rewrite_py(
        tmp_path,
        "loop.old",
        "loop.new",
        True,
        post_rewrite,
        report=sys.stdout,
    ) == (1, 0)
    assert source.read_text() == "from loop.old import value\n"
    assert post_rewrite[source] == "from loop.new import value\n"


def test_files_and_session_filtering(tmp_path: Path) -> None:
    """File helpers include hidden source and exclude session transcripts."""
    (tmp_path / ".git").mkdir()
    visible = tmp_path / "visible.py"
    hidden = tmp_path / ".hidden.py"
    session = tmp_path / ".sagent" / "sessions" / "history.py"
    session.parent.mkdir(parents=True)
    for path in (visible, hidden, session):
        path.write_text("x\n")

    assert _files(tmp_path, patterns=("*.py",)) == [hidden, visible]
    assert _in_sessions(session)
    assert not _in_sessions(visible)


def test_git_root_and_git_tracked_use_the_requested_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git helpers identify roots and tracked files without global config."""
    config = tmp_path / "gitconfig"
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    source = tmp_path / "source.py"
    source.write_text("x\n")
    _init_git_repo(tmp_path, "source.py")

    nested = tmp_path / "nested"
    nested.mkdir()
    monkeypatch.chdir(nested)
    assert git_root() == tmp_path
    assert _git_tracked(source, tmp_path)
    assert not _git_tracked(tmp_path / "missing.py", tmp_path)


def test_move_supports_plain_and_git_paths(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Move uses shutil when git staging is disabled and Git when tracked."""
    source = tmp_path / "source.py"
    destination = tmp_path / "destination.py"
    source.write_text("x\n")

    _move(source, destination, tmp_path, False)

    assert destination.read_text() == "x\n"
    assert not source.exists()

    tracked_source = tmp_path / "tracked.py"
    tracked_destination = tmp_path / "tracked-destination.py"
    tracked_source.write_text("x\n")
    run = Mock(return_value=Mock(returncode=0))
    tracked_mock = Mock(return_value=True)
    monkeypatch.setattr(dubthee, "_git_tracked", tracked_mock)
    monkeypatch.setattr(subprocess, "run", run)

    _move(tracked_source, tracked_destination, tmp_path, True)

    tracked_mock.assert_called_once_with(tracked_source, tmp_path)
    run.assert_called_once_with(
        (
            "git",
            "-C",
            str(tmp_path),
            "mv",
            str(tracked_source),
            str(tracked_destination),
        ),
        check=True,
    )


def test_move_uses_git_for_tracked_and_shutil_for_untracked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Git moves stage tracked files and plain moves handle untracked files."""
    config = tmp_path / "gitconfig"
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    tracked = tmp_path / "tracked.py"
    tracked.write_text("x\n")
    _init_git_repo(tmp_path, "tracked.py")
    tracked_destination = tmp_path / "tracked-new.py"

    _move(tracked, tracked_destination, tmp_path, True)

    assert tracked_destination.exists()
    assert not tracked.exists()
    untracked = tmp_path / "untracked.py"
    untracked.write_text("x\n")
    untracked_destination = tmp_path / "untracked-new.py"

    _move(untracked, untracked_destination, tmp_path, True)

    assert untracked_destination.exists()
    assert not untracked.exists()


def test_git_tracked_checks_command_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tracked-file detection captures Git output and checks its status."""
    run = Mock(return_value=Mock(returncode=1))
    monkeypatch.setattr(subprocess, "run", run)
    path = tmp_path / "source.py"

    assert not _git_tracked(path, tmp_path)
    run.assert_called_once_with(
        ("git", "-C", str(tmp_path), "ls-files", "--error-unmatch", str(path)),
        capture_output=True,
        check=False,
    )


def test_rename_pkg_handles_modules_and_existing_destinations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Renames support single modules and reject occupied destinations."""
    source = tmp_path / "loop" / "old.py"
    source.parent.mkdir(parents=True)
    source.write_text("x\n")
    assert rename_pkg(
        tmp_path,
        "loop.old",
        "nested.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert (tmp_path / "nested" / "new.py").read_text() == "x\n"
    assert capsys.readouterr().out.splitlines() == ["  loop/old.py -> nested/new.py"]

    occupied_source = tmp_path / "loop" / "occupied.py"
    occupied_source.write_text("x\n")
    occupied_destination = tmp_path / "loop" / "target.py"
    occupied_destination.write_text("existing\n")
    assert not rename_pkg(
        tmp_path,
        "loop.occupied",
        "loop.target",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert occupied_source.exists()


def test_update_symlinks_supports_rename_and_dry_run(tmp_path: Path) -> None:
    """Symlink updates can rename matching leaves and preserve dry runs."""
    renamed = tmp_path / "old"
    renamed.symlink_to("loop/old/bin")
    untouched = tmp_path / "other"
    untouched.symlink_to("unrelated/target")

    assert (
        update_symlinks(
            tmp_path,
            "loop.old",
            "loop.new",
            False,
            True,
            report=sys.stdout,
        )
        == 1
    )
    assert not renamed.exists()
    assert (tmp_path / "new").readlink() == Path("loop/new/bin")
    assert untouched.readlink() == Path("unrelated/target")

    dry = tmp_path / "dry"
    dry.symlink_to("loop/old/bin")
    assert (
        update_symlinks(tmp_path, "loop.old", "loop.new", True, True, report=sys.stdout)
        == 1
    )
    assert dry.readlink() == Path("loop/old/bin")


def test_rename_pkg_passes_move_context_and_git_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Package moves receive the repository root and selected Git mode."""
    source = tmp_path / "old"
    source.mkdir()
    move = Mock()
    monkeypatch.setattr(dubthee, "_move", move)

    assert rename_pkg(
        tmp_path,
        "old",
        "new",
        False,
        True,
        report=sys.stdout,
        errors=sys.stderr,
    )
    move.assert_called_once_with(source, tmp_path / "new", tmp_path, True)


def test_rename_pkg_requires_recursive_destination_creation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Module moves create every missing destination parent."""
    source = tmp_path / "old.py"
    source.write_text("x\n")
    original_mkdir = Path.mkdir
    mkdir_calls: list[dict[str, bool]] = []

    def mkdir(
        path: Path,
        mode: int = 0o777,
        *,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        mkdir_calls.append({"parents": parents, "exist_ok": exist_ok})
        original_mkdir(path, mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", mkdir)
    assert rename_pkg(
        tmp_path,
        "old",
        "deep.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert any(call.get("parents") is True for call in mkdir_calls)


def test_update_symlinks_reports_all_matches_and_handles_leaf_names(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Symlink scans continue past nonmatches and rename only matching leaves."""
    (tmp_path / "regular").write_text("x\n")
    wrong = tmp_path / "wrong"
    wrong.symlink_to("other/path")
    matching = tmp_path / "leaf"
    matching.symlink_to("pkg/parent/deep/extra/old/target")
    matching_leaf = tmp_path / "old"
    matching_leaf.symlink_to("pkg/parent/deep/extra/old/target")

    assert (
        update_symlinks(
            tmp_path,
            "pkg.parent.deep.extra.old",
            "pkg.parent.deep.extra.new",
            False,
            True,
            report=sys.stdout,
        )
        == 2
    )
    assert wrong.readlink() == Path("other/path")
    assert matching.readlink() == Path("pkg/parent/deep/extra/new/target")
    assert not matching_leaf.is_symlink()
    assert (tmp_path / "new").readlink() == Path("pkg/parent/deep/extra/new/target")
    output = capsys.readouterr().out
    assert (
        output.count(
            "pkg/parent/deep/extra/old/target -> pkg/parent/deep/extra/new/target",
        )
        == 2
    )
    assert "rename: old -> new" in output


def test_update_symlinks_does_not_break_on_nonmatching_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-symlinks and nonmatching targets do not stop later matches."""
    regular = tmp_path / "regular"
    regular.write_text("x\n")
    wrong = tmp_path / "wrong"
    wrong.symlink_to("other")
    matching = tmp_path / "matching"
    matching.symlink_to("pkg/old")
    monkeypatch.setattr(
        dubthee,
        "_files",
        Mock(return_value=[regular, wrong, matching]),
    )

    assert (
        update_symlinks(tmp_path, "pkg.old", "pkg.new", True, False, report=sys.stdout)
        == 1
    )
    assert matching.readlink() == Path("pkg/old")


def test_rename_pkg_reports_missing_and_module_destination_refusal(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing sources and occupied module destinations remain refusals."""
    assert not rename_pkg(
        tmp_path,
        "loop.missing",
        "loop.new",
        True,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    missing_output = capsys.readouterr().out
    assert "no package dir or module at loop/missing" in missing_output
    source = tmp_path / "loop" / "occupied.py"
    source.parent.mkdir(parents=True)
    source.write_text("x\n")
    destination = tmp_path / "loop" / "target.py"
    destination.write_text("existing\n")

    assert not rename_pkg(
        tmp_path,
        "loop.occupied",
        "loop.target",
        True,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert "already exists" in capsys.readouterr().err
    assert source.exists()


def test_rename_pkg_merges_directory_files_when_destination_exists(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Directory merges preserve existing destination files and move others."""
    source = tmp_path / "loop" / "old"
    (source / "unique" / "deeper").mkdir(parents=True)
    (source / "unique" / "deeper" / "only-old.txt").write_text("old\n")
    (source / "unique" / "deeper" / "second-old.txt").write_text("second\n")
    destination = tmp_path / "loop" / "new"
    destination.mkdir()
    (destination / "nested" / "deeper").mkdir(parents=True)
    (destination / "nested" / "deeper" / "existing.txt").write_text("new\n")

    assert rename_pkg(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert (destination / "unique" / "deeper" / "only-old.txt").read_text() == "old\n"
    assert (destination / "nested" / "deeper" / "existing.txt").read_text() == "new\n"
    assert not source.exists()
    assert "only-old.txt" in capsys.readouterr().out


def test_rename_pkg_merge_leaves_ignored_files_behind(tmp_path: Path) -> None:
    """A bytecode cache present at both ends is not a collision."""
    subprocess.run(  # noqa: S603 -- fixed git argv.
        ["git", "init", "-q", str(tmp_path)],  # noqa: S607 -- git on PATH.
        check=True,
    )
    (tmp_path / ".gitignore").write_text("__pycache__/\n")
    for side in ("old", "new"):
        (tmp_path / "loop" / side / "__pycache__").mkdir(parents=True)
        (tmp_path / "loop" / side / "__pycache__" / "a.pyc").write_bytes(b"\0")
    (tmp_path / "loop" / "old" / "branch_only.py").write_text("x = 1\n")

    assert rename_pkg(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert (tmp_path / "loop" / "new" / "branch_only.py").read_text() == "x = 1\n"
    assert (tmp_path / "loop" / "old" / "__pycache__" / "a.pyc").exists()


def test_rename_pkg_merge_preserves_move_context(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Merged file moves retain the repository and Git-mode arguments."""
    source = tmp_path / "old" / "deep" / "file.txt"
    source.parent.mkdir(parents=True)
    source.write_text("x\n")
    destination = tmp_path / "new"
    destination.mkdir()
    original_move = dubthee._move
    calls: list[tuple[Path, Path, Path, bool]] = []

    def move(src: Path, dst: Path, root: Path, use_git: bool) -> None:
        calls.append((src, dst, root, use_git))
        original_move(src, dst, root, use_git)

    monkeypatch.setattr(dubthee, "_move", move)

    assert rename_pkg(
        tmp_path,
        "old",
        "new",
        False,
        True,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert calls == [(source, destination / "deep" / "file.txt", tmp_path, True)]
    assert (destination / "deep" / "file.txt").read_text() == "x\n"


def test_rename_pkg_refuses_module_when_destination_is_directory(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Module moves refuse directories at their destination path."""
    source = tmp_path / "old.py"
    source.write_text("x\n")
    (tmp_path / "new.py").mkdir()

    assert not rename_pkg(
        tmp_path,
        "old",
        "new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert source.exists()
    assert "already exists" in capsys.readouterr().err


def test_rename_pkg_directory_collision_moves_nothing_and_reports_all(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Directory collisions are reported in full before any file moves."""
    source = tmp_path / "loop" / "old"
    source.mkdir(parents=True)
    destination = tmp_path / "loop" / "new"
    destination.mkdir()
    for name in ("a.txt", "b.txt"):
        (source / name).write_text(f"source {name}\n")
        (destination / name).write_text(f"destination {name}\n")

    assert not rename_pkg(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert sorted(path.name for path in source.iterdir()) == ["a.txt", "b.txt"]
    errors = capsys.readouterr().err
    assert "a.txt" in errors
    assert "b.txt" in errors


def test_rename_pkg_dry_run_and_real_move(tmp_path: Path) -> None:
    """Package renames report missing sources and move existing packages."""
    assert not rename_pkg(
        tmp_path,
        "loop.old",
        "loop.new",
        True,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    source = tmp_path / "loop" / "old"
    source.mkdir(parents=True)
    (source / "__init__.py").write_text("x\n")

    assert rename_pkg(
        tmp_path,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert (tmp_path / "loop" / "new" / "__init__.py").exists()


def test_update_symlinks_retargets_and_preserves_names(tmp_path: Path) -> None:
    """Symlink updates replace targets without renaming command names."""
    link = tmp_path / "command"
    link.symlink_to("loop/old/bin")

    assert (
        update_symlinks(
            tmp_path,
            "loop.old",
            "loop.new",
            False,
            False,
            report=sys.stdout,
        )
        == 1
    )
    assert link.readlink() == Path("loop/new/bin")


def test_update_symlinks_resolves_outside_and_inside_moved_tree(tmp_path: Path) -> None:
    """Relative links follow package targets across moved directory depth."""
    package = tmp_path / "loop" / "labs" / "pkg" / "alpha"
    (package / "nested" / "deep").mkdir(parents=True)
    target = package / "archive" / "x.md"
    target.parent.mkdir()
    target.write_text("x\n")
    shared = tmp_path / "loop" / "labs" / "shared" / "x.md"
    shared.parent.mkdir()
    shared.write_text("shared\n")
    external = tmp_path / "loop" / "lib" / "deep" / "links"
    external.mkdir(parents=True)
    external_link = external / "archive-link"
    external_link.symlink_to("../../../labs/pkg/alpha/archive/x.md")
    internal_link = package / "nested" / "deep" / "link"
    internal_link.symlink_to("../../../shared/x.md")

    assert (
        update_symlinks(
            tmp_path,
            "loop.labs.pkg.alpha",
            "loop.labs.pkg.fam.alpha",
            False,
            False,
            report=sys.stdout,
        )
        == 2
    )
    assert rename_pkg(
        tmp_path,
        "loop.labs.pkg.alpha",
        "loop.labs.pkg.fam.alpha",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    moved_package = tmp_path / "loop" / "labs" / "pkg" / "fam" / "alpha"
    assert external_link.readlink() == Path("../../../labs/pkg/fam/alpha/archive/x.md")
    moved_link = moved_package / "nested" / "deep" / "link"
    assert moved_link.readlink() == Path("../../../../shared/x.md")


def test_update_symlinks_handles_single_segment_names(tmp_path: Path) -> None:
    """Leaf extraction handles module names without a dotted parent."""
    link = tmp_path / "old"
    link.symlink_to("old/bin")

    assert update_symlinks(tmp_path, "old", "new", False, True, report=sys.stdout) == 1
    assert (tmp_path / "new").readlink() == Path("new/bin")
    assert not link.is_symlink()


def test_main_runs_the_rename_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Main passes every parsed value through the complete pipeline."""
    rewrite_py_mock = Mock(return_value=(2, 3))
    rewrite_cfg_mock = Mock(return_value=4)
    update_symlinks_mock = Mock(return_value=5)
    rename_pkg_mock = Mock(return_value=True)
    depth_sites = [f"site-{i}" for i in range(21)]
    leftover = [f"left-{i}" for i in range(21)]
    parents_sites_mock = Mock(return_value=depth_sites)
    find_stragglers_mock = Mock(return_value=leftover)
    scope = tmp_path / "scope"
    scope.mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dubthee, "git_root", Mock(return_value=tmp_path))
    scope_warning_mock = Mock(return_value="warning")
    tracked_mock = Mock(return_value=True)
    monkeypatch.setattr(dubthee, "scope_warning", scope_warning_mock)
    monkeypatch.setattr(dubthee, "_git_tracked", tracked_mock)
    monkeypatch.setattr(dubthee, "rewrite_py", rewrite_py_mock)
    monkeypatch.setattr(dubthee, "rewrite_cfg", rewrite_cfg_mock)
    monkeypatch.setattr(dubthee, "update_symlinks", update_symlinks_mock)
    monkeypatch.setattr(dubthee, "rename_pkg", rename_pkg_mock)
    monkeypatch.setattr(dubthee, "parents_sites", parents_sites_mock)
    monkeypatch.setattr(dubthee, "find_stragglers", find_stragglers_mock)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dubthee.py",
            "loop.old",
            "loop.util.new",
            "--root",
            str(scope),
            "--dry-run",
            "--rename-symlinks",
        ],
    )

    assert dubthee.main() == 0
    post_rewrite: dict[Path, str] = {}
    rewrite_py_mock.assert_called_once_with(
        scope,
        "loop.old",
        "loop.util.new",
        True,
        post_rewrite,
        report=sys.stdout,
    )
    rewrite_cfg_mock.assert_called_once_with(
        scope,
        "loop.old",
        "loop.util.new",
        True,
        post_rewrite,
        report=sys.stdout,
    )
    update_symlinks_mock.assert_called_once_with(
        scope,
        "loop.old",
        "loop.util.new",
        True,
        True,
        report=sys.stdout,
    )
    rename_pkg_mock.assert_called_once_with(
        scope,
        "loop.old",
        "loop.util.new",
        True,
        True,
        report=sys.stdout,
        errors=sys.stderr,
    )
    parents_sites_mock.assert_called_once_with(scope / "loop" / "util" / "new")
    find_stragglers_mock.assert_called_once_with(scope, "loop.old", post_rewrite)
    scope_warning_mock.assert_called_once_with(
        root=scope,
        source="loop.old",
        repo=tmp_path,
    )
    tracked_mock.assert_called_once_with(tmp_path / "loop" / "old", tmp_path)
    output = capsys.readouterr().out
    lines = output.splitlines()
    assert lines[0] == f"[dry run] loop.old -> loop.util.new (root: {scope})"
    assert lines[1] == ""
    assert lines[2] == "warning"
    assert (
        lines[4]
        == "NOTE: the move is staged with `git mv` in a SHARED worktree; confirm before moving files you do not own."
    )
    assert lines[6:10] == ["Rewrite Python files:", "", "Rewrite configs:", ""]
    assert lines[10:14] == ["Update symlinks:", "", "Rename package:", ""]
    assert "\nRename package:\n" in output
    assert "\nRewrite Python files:\n" in output
    assert "\nRewrite configs:\n" in output
    assert "\nUpdate symlinks:\n" in output
    assert "[dry run] loop.old -> loop.util.new" in output
    assert "warning" in output
    assert "NOTE: the move is staged" in output
    assert "2 imports + 3 other refs + 4 config refs + 5 symlinks" in output
    assert "changed directory depth" in output
    assert "site-0" in output
    assert output.count("... and 1 more") == 2
    assert "left-0" in output
    assert "site-20" not in output
    assert "left-20" not in output
    assert "... and 1 more" in output


def test_add_arguments_registers_every_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """The registered flags parse into the typed view main reads."""
    monkeypatch.setenv("COLUMNS", "80")
    parser = argparse.ArgumentParser()
    _add_arguments(parser)
    flags = cast(
        "Flags",
        parser.parse_args(
            [
                "loop.old",
                "loop.new",
                "--dry-run",
                "--root",
                "root-dir",
                "--no-git",
                "--rename-symlinks",
            ],
        ),
    )

    assert flags.source == "loop.old"
    assert flags.dest == "loop.new"
    assert flags.root == "root-dir"
    assert flags.dry_run
    assert not flags.use_git
    assert flags.rename_symlinks
    help_text = parser.format_help()
    assert "Old dotted module path" in help_text
    assert "New dotted module path" in help_text
    assert "--no-git" in help_text
    assert "--rename-symlinks" in help_text


def test_main_help_includes_usage_and_options(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The executable help retains its usage and example text."""
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "--help"])

    with pytest.raises(SystemExit) as error:
        dubthee.main()

    assert error.value.code == 0
    output = capsys.readouterr().out
    assert (
        output
        == """usage: dubthee.py [-h] [--root ROOT] [--dry-run] [--no-git]
                  [--rename-symlinks]
                  source dest

Rename a Python package and update all call sites in a monorepo.

Examples:
  dubthee myproject.experimental.antic myproject.lib.antic --root . --dry-run
  python -m codedoctor.dubthee myproject.experimental.antic myproject.lib.antic

positional arguments:
  source             Old dotted module path (e.g. pkg.lib.foo)
  dest               New dotted module path (e.g. pkg.lib.bar)

options:
  -h, --help         show this help message and exit
  --root ROOT        Rewrite scope (default: source package dir). Pass repo
                     root to update external consumers too.
  --dry-run
  --no-git           Move files with shutil instead of the default staged git
                     mv.
  --rename-symlinks  Also rename a matching symlink's leaf (default: retarget
                     only, preserving the symlink name as a stable CLI
                     command).
"""
    )


def test_main_uses_default_source_scope_and_no_git(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Without --root, main scopes to the source package and honors --no-git."""
    source_root = tmp_path / "loop" / "old"
    source_root.mkdir(parents=True)
    rewrite_py_mock = Mock(return_value=(0, 0))
    rewrite_cfg_mock = Mock(return_value=0)
    update_symlinks_mock = Mock(return_value=0)
    rename_pkg_mock = Mock(return_value=True)
    parents_sites_mock = Mock(return_value=[])
    find_stragglers_mock = Mock(return_value=[])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dubthee, "git_root", Mock(return_value=None))
    monkeypatch.setattr(dubthee, "scope_warning", Mock(return_value=""))
    monkeypatch.setattr(dubthee, "rewrite_py", rewrite_py_mock)
    monkeypatch.setattr(dubthee, "rewrite_cfg", rewrite_cfg_mock)
    monkeypatch.setattr(dubthee, "update_symlinks", update_symlinks_mock)
    monkeypatch.setattr(dubthee, "rename_pkg", rename_pkg_mock)
    monkeypatch.setattr(dubthee, "parents_sites", parents_sites_mock)
    monkeypatch.setattr(dubthee, "find_stragglers", find_stragglers_mock)
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "loop.old", "loop.new", "--no-git"])

    assert dubthee.main() == 0
    post_rewrite: dict[Path, str] = {}
    rewrite_py_mock.assert_called_once_with(
        source_root,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    )
    rewrite_cfg_mock.assert_called_once_with(
        source_root,
        "loop.old",
        "loop.new",
        False,
        post_rewrite,
        report=sys.stdout,
    )
    update_symlinks_mock.assert_called_once_with(
        source_root,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
    )
    rename_pkg_mock.assert_called_once_with(
        source_root,
        "loop.old",
        "loop.new",
        False,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    parents_sites_mock.assert_called_once_with(source_root / "loop" / "new")
    find_stragglers_mock.assert_called_once_with(source_root, "loop.old", post_rewrite)
    assert "NOTE: the move is staged" not in capsys.readouterr().out


def test_main_uses_repo_root_for_moved_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A repo-root scope computes the moved package directly under the repo."""
    rewrite_py_mock = Mock(return_value=(0, 0))
    rewrite_cfg_mock = Mock(return_value=0)
    update_symlinks_mock = Mock(return_value=0)
    rename_pkg_mock = Mock(return_value=True)
    parents_sites_mock = Mock(return_value=[])
    find_stragglers_mock = Mock(return_value=[])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(dubthee, "git_root", Mock(return_value=tmp_path))
    monkeypatch.setattr(dubthee, "scope_warning", Mock(return_value=""))
    monkeypatch.setattr(dubthee, "rewrite_py", rewrite_py_mock)
    monkeypatch.setattr(dubthee, "rewrite_cfg", rewrite_cfg_mock)
    monkeypatch.setattr(dubthee, "update_symlinks", update_symlinks_mock)
    monkeypatch.setattr(dubthee, "rename_pkg", rename_pkg_mock)
    monkeypatch.setattr(dubthee, "parents_sites", parents_sites_mock)
    monkeypatch.setattr(dubthee, "find_stragglers", find_stragglers_mock)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dubthee.py", "loop.old", "loop.new", "--root", str(tmp_path), "--no-git"],
    )

    assert dubthee.main() == 0
    parents_sites_mock.assert_called_once_with(tmp_path / "loop" / "new")


def test_main_does_not_print_depth_review_without_sites(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A depth change alone does not print an empty review section."""
    no_sites: list[str] = []
    for name, result in (
        ("git_root", tmp_path),
        ("scope_warning", ""),
        ("rewrite_py", (0, 0)),
        ("rewrite_cfg", 0),
        ("update_symlinks", 0),
        ("rename_pkg", True),
        ("parents_sites", no_sites),
        ("find_stragglers", no_sites),
    ):
        value = Mock(return_value=result)
        monkeypatch.setattr(dubthee, name, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "old", "new.part", "--no-git"])

    assert dubthee.main() == 0
    assert "changed directory depth" not in capsys.readouterr().out


def test_main_rejects_unrecognized_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Main reports unrecognized arguments with the complete parser message."""
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "old", "new", "--bad", "--worse"])

    with pytest.raises(SystemExit, match=r"2") as error:
        dubthee.main()

    assert error.value.code == 2
    assert capsys.readouterr().err.endswith(
        "dubthee.py: error: unrecognized arguments: --bad --worse\n",
    )


def test_main_prints_exactly_twenty_review_items_without_truncation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Exactly twenty review items print without an ellipsis or dry-run tag."""
    for name, result in (
        ("git_root", tmp_path),
        ("scope_warning", ""),
        ("rewrite_py", (0, 0)),
        ("rewrite_cfg", 0),
        ("update_symlinks", 0),
        ("rename_pkg", True),
        ("parents_sites", [f"site-{i}" for i in range(20)]),
        ("find_stragglers", [f"left-{i}" for i in range(20)]),
    ):
        monkeypatch.setattr(dubthee, name, Mock(return_value=result))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        ["dubthee.py", "loop.old", "loop.util.new", "--no-git"],
    )

    assert dubthee.main() == 0

    output = capsys.readouterr().out
    assert not output.startswith("[dry run]")
    assert "XXXX" not in output
    assert "changed directory depth" in output
    assert "Remaining references (20):" in output
    assert output.count("site-") == 20
    assert output.count("left-") == 20
    assert "site-20" not in output
    assert "left-20" not in output
    assert "... and" not in output


@pytest.mark.parametrize("dry_run", [True, False])
def test_main_adjusts_parents_in_the_moved_python_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    dry_run: bool,
) -> None:
    """A dry run reads the package where it is, a real move where it went."""
    old_dir = tmp_path / "loop" / "old"
    (old_dir / "sub").mkdir(parents=True)
    (old_dir / "sub" / "a.py").write_text("")
    (old_dir / "notes.md").write_text("")
    for name, result in (
        ("git_root", tmp_path),
        ("scope_warning", ""),
        ("rewrite_py", (0, 0)),
        ("rewrite_cfg", 0),
        ("update_symlinks", 0),
        ("rename_pkg", True),
        ("parents_sites", list[str]()),
        ("find_stragglers", list[str]()),
    ):
        monkeypatch.setattr(dubthee, name, Mock(return_value=result))
    adjust = Mock(return_value=0)
    monkeypatch.setattr(dubthee, "adjust_parents", adjust)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dubthee.py",
            "loop.old",
            "loop.util.new",
            "--root",
            str(tmp_path),
            "--no-git",
            *(["--dry-run"] if dry_run else []),
        ],
    )

    assert dubthee.main() == 0

    adjust.assert_called_once_with(
        old_dir if dry_run else tmp_path / "loop" / "util" / "new",
        [Path("sub/a.py")],
        1,
        dry_run,
        report=sys.stdout,
    )
    assert "\nAdjust .parents[N] past the package:\n" in capsys.readouterr().out


def test_main_skips_depth_review_when_dotted_depth_is_unchanged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Matching dotted depths skip review sites even when sites exist."""
    for name, result in (
        ("git_root", tmp_path),
        ("scope_warning", ""),
        ("rewrite_py", (0, 0)),
        ("rewrite_cfg", 0),
        ("update_symlinks", 0),
        ("rename_pkg", True),
        ("parents_sites", ["site-0"]),
        ("find_stragglers", list[str]()),
    ):
        monkeypatch.setattr(dubthee, name, Mock(return_value=result))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "old.pkg", "new.pkg", "--no-git"])

    assert dubthee.main() == 0
    assert "changed directory depth" not in capsys.readouterr().out


@pytest.mark.parametrize(("tracked", "noted"), [(True, True), (False, False)])
def test_main_notes_a_git_move_only_for_a_tracked_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tracked: bool,
    noted: bool,
) -> None:
    """An untracked source moves without git, so no shared-worktree note."""
    for name, result in (
        ("git_root", tmp_path),
        ("scope_warning", ""),
        ("_git_tracked", tracked),
        ("rewrite_py", (0, 0)),
        ("rewrite_cfg", 0),
        ("update_symlinks", 0),
        ("rename_pkg", False),
        ("parents_sites", list[str]()),
        ("find_stragglers", list[str]()),
    ):
        monkeypatch.setattr(dubthee, name, Mock(return_value=result))
    adjust = Mock(return_value=0)
    monkeypatch.setattr(dubthee, "adjust_parents", adjust)
    monkeypatch.setattr(sys, "argv", ["dubthee.py", "old", "new"])

    assert dubthee.main() == 0

    output = capsys.readouterr().out
    assert ("NOTE: the move is staged with `git mv`" in output) is noted
    assert "Adjust .parents[N]" not in output
    adjust.assert_not_called()


def test_git_root_is_none_outside_a_repository(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    assert git_root() is None


def test_parents_sites_is_empty_for_a_missing_package(tmp_path: Path) -> None:
    assert parents_sites(tmp_path / "absent") == []


def test_find_stragglers_reports_a_top_level_module(tmp_path: Path) -> None:
    (tmp_path / "use.py").write_text("import alpha\n")

    assert find_stragglers(tmp_path, "alpha", {}) == ["use.py:1: import alpha"]


def test_rename_pkg_dry_run_moves_nothing(tmp_path: Path) -> None:
    """A dry run reports both a fresh move and a merge, and touches no file."""
    fresh = tmp_path / "fresh" / "a.py"
    fresh.parent.mkdir()
    fresh.write_text("x\n")
    merged = tmp_path / "old" / "b.py"
    merged.parent.mkdir()
    merged.write_text("y\n")
    (tmp_path / "new").mkdir()

    assert rename_pkg(
        tmp_path,
        "fresh",
        "moved",
        True,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )
    assert rename_pkg(
        tmp_path,
        "old",
        "new",
        True,
        False,
        report=sys.stdout,
        errors=sys.stderr,
    )

    assert fresh.read_text() == "x\n"
    assert merged.read_text() == "y\n"
    assert not (tmp_path / "moved").exists()
    assert list((tmp_path / "new").iterdir()) == []


def test_update_symlinks_dry_run_keeps_a_matching_leaf_name(tmp_path: Path) -> None:
    link = tmp_path / "old"
    link.symlink_to("loop/old/bin")

    assert (
        update_symlinks(tmp_path, "loop.old", "loop.new", True, True, report=sys.stdout)
        == 1
    )

    assert link.readlink() == Path("loop/old/bin")
    assert not (tmp_path / "new").is_symlink()


def test_update_symlinks_retargets_a_link_to_a_moved_module_file(
    tmp_path: Path,
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "old.py").write_text("x = 1\n")
    (tmp_path / "bin").mkdir()
    link = tmp_path / "bin" / "tool"
    link.symlink_to("../pkg/old.py")
    sibling = tmp_path / "bin" / "other"
    sibling.symlink_to("../pkg/old_helper.py")

    assert (
        update_symlinks(tmp_path, "pkg.old", "pkg.new", False, False, report=sys.stdout)
        == 1
    )

    assert link.readlink() == Path("../pkg/new.py")
    assert sibling.readlink() == Path("../pkg/old_helper.py")


def test_text_passes_skip_a_symlink_to_a_file_they_already_read(tmp_path: Path) -> None:
    """A link's text is its target's: rewriting or reporting it twice is wrong."""
    target = tmp_path / "tool.sh"
    target.write_text("run pkg.old\n")
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "tool").symlink_to("../tool.sh")
    post_rewrite: dict[Path, str] = {}

    assert (
        rewrite_cfg(
            tmp_path,
            "pkg.old",
            "pkg.new",
            True,
            post_rewrite,
            report=sys.stdout,
        )
        == 1
    )

    assert set(post_rewrite) == {target}
    assert find_stragglers(tmp_path, "pkg.old", {}) == ["tool.sh:1: run pkg.old"]


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
