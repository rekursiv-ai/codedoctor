# ruff: noqa: T201 -- A CLI whose report of every rewrite goes to stdout.
"""Rename a Python package and update all call sites in a monorepo.

Examples:
  dubthee myproject.experimental.antic myproject.lib.antic --root . --dry-run
  python -m codedoctor.dubthee myproject.experimental.antic myproject.lib.antic

"""

# Stragglers:
#
# Dry-run:
#    find . -type f \( -name '*.py' -o -name '*.md' \) -exec \
#      grep -l 'antic' {} + | while read f; do
#        sed -nE 's/\bantic\b/rabble/g; s/\bantic_/rabble_/g; s/_antic\b/_rabble/g; s/_antic_/_rabble_/gp' "$f" | \
#          sed "s|^|$f: |"
#      done
#
#
# Actual:
#    find . -type f \( -name '*.py' -o -name '*.md' \) -exec \
#      sed -i -E 's/\bantic\b/rabble/g; s/\bantic_/rabble_/g; s/_antic\b/_rabble/g; s/_antic_/_rabble_/g' {} +.

from __future__ import annotations

from collections import Counter
from fnmatch import fnmatch
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple, Protocol, TextIO, cast

import argparse
import ast
import difflib
import io
import itertools
import os
import re
import shutil
import subprocess
import sys
import tokenize

from codedoctor.lib.files import walk
from codedoctor.lib.files.grep import Query, grep


if TYPE_CHECKING:
    from collections.abc import Callable


# ``.parents[N]`` counted from the file itself, and from its directory ``_CWD``.
_FILE_PARENTS: Final = re.compile(
    r"(?P<anchor>(?:\bpathlib\.)?\bPath\(__file__\)(?:\.resolve\(\))?)"
    r"\.parents\[(?P<index>\d+)\]",
)
_CWD_PARENTS: Final = re.compile(r"(?P<anchor>\b_CWD)\.parents\[(?P<index>\d+)\]")
_CWD_DEFINITION: Final = re.compile(
    r"^_CWD(?:: Final)? = (?:pathlib\.)?Path\(__file__\)\.resolve\(\)\.parent$",
    re.MULTILINE,
)


def git_root() -> Path | None:
    """Git root.

    Returns:
      path: The Path | None.

    """
    for path in (Path.cwd(), *Path.cwd().parents):
        if (path / ".git").exists():
            return path
    return None


class _Spelling(NamedTuple):
    pattern: re.Pattern[str]
    replace: Callable[[re.Match[str]], str]


def rewrite_py(
    root: Path,
    old: str,
    new: str,
    dry_run: bool,
    post_rewrite: dict[Path, str],
    *,
    report: TextIO,
) -> tuple[int, int]:
    """Rewrite py.

    Args:
      root: Repo root directory to scan.
      old: Old dotted module path (e.g., pkg.lib.foo).
      new: New dotted module path (e.g., pkg.lib.bar).
      dry_run: Whether to skip writing changes.
      post_rewrite: Accumulates rewritten file contents by path.
      report: Where each rewritten line is written, before and after.

    Returns:
      imports: Import statements rewritten.
      others: Other lines rewritten: string, path and comment spellings, and uses
        of a renamed leaf bound by ``from <parent> import <leaf>``.

    """
    import_pat = re.compile(rf"^(\s*(?:from|import)\s+){re.escape(old)}\b")
    # A module rename implies a filesystem-path rename: every spelling of the
    # path in strings and comments follows.
    spellings = _spellings(old, new)
    n_imports = 0
    n_strings = 0
    for path_text in grep(
        root,
        Query(
            # Every spelling holds the leaf name; the spellings decide the rest.
            pattern=re.escape(old.rpartition(".")[2]),
            exclude="**/.sagent/sessions/**",
        ),
    ):
        path = Path(path_text)
        if path.suffix and path.suffix != ".py":
            continue
        if not path.suffix and not _has_python_shebang(path):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        lines = text.split("\n")
        out: list[str] = []
        # pragma: no mutate start -- False and None are equivalent gate values.
        touched = False
        # pragma: no mutate end
        for i, line in enumerate(lines):
            m = import_pat.match(line)
            if m:
                new_line = _respell(m.group(1) + new + line[m.end() :], spellings)
                print(
                    f"  {path.relative_to(root)}:{i + 1}: {line.strip()}",
                    file=report,
                )
                print(f"    -> {new_line.strip()}", file=report)
                out.append(new_line)
                touched = True
                n_imports += 1
            elif (new_line := _respell(line, spellings)) != line:
                print(
                    f"  {path.relative_to(root)}:{i + 1}: {line.strip()}",
                    file=report,
                )
                print(f"    -> {new_line.strip()}", file=report)
                out.append(new_line)
                touched = True
                n_strings += 1
            else:
                out.append(line)
        content = "\n".join(out)
        renamed, statements, uses = _rename_parent_import(content, old, new)
        _print_changes(path.relative_to(root), content, renamed, report=report)
        n_imports += statements
        n_strings += uses
        post_rewrite[path] = renamed
        if (touched or statements) and not dry_run:
            path.write_text(renamed)
    return n_imports, n_strings


def rewrite_cfg(
    root: Path,
    old: str,
    new: str,
    dry_run: bool,
    post_rewrite: dict[Path, str],
    *,
    report: TextIO,
) -> int:
    """Rewrite cfg.

    Args:
      root: Repo root directory to scan.
      old: Old dotted module path.
      new: New dotted module path.
      dry_run: Whether to skip writing changes.
      post_rewrite: Accumulates rewritten file contents by path.
      report: Where each rewritten line is written, before and after.

    Returns:
      count: Number of config file lines updated.

    """
    spellings = _spellings(old, new)
    count = 0
    for path in _text_files(root):
        if path.suffix == ".py" or _has_python_shebang(path):
            continue
        try:
            text = path.read_text()
        except (UnicodeDecodeError, OSError):
            continue
        lines = text.split("\n")
        out: list[str] = []
        # pragma: no mutate start -- False and None are equivalent gate values.
        touched = False
        # pragma: no mutate end
        for i, line in enumerate(lines):
            new_line = _respell(line, spellings)
            if new_line != line:
                print(
                    f"  {path.relative_to(root)}:{i + 1}: {line.strip()}",
                    file=report,
                )
                print(f"    -> {new_line.strip()}", file=report)
                touched = True
                count += 1
            out.append(new_line)
        content = "\n".join(out)
        post_rewrite[path] = content
        if touched and not dry_run:
            path.write_text(content)
    return count


def rename_pkg(
    root: Path,
    old: str,
    new: str,
    dry_run: bool,
    use_git: bool,
    *,
    report: TextIO,
    errors: TextIO,
) -> bool:
    """Rename pkg.

    Args:
      root: Repo root directory containing the package.
      old: Old dotted module path.
      new: New dotted module path.
      dry_run: Whether to skip the rename.
      use_git: Whether to move via git instead of shutil.
      report: Where each move is written.
      errors: Where each destination that already exists is written.

    Returns:
      result: True if the move succeeded; False if the source was not found.

    """
    old_p = root / old.replace(".", "/")
    new_p = root / new.replace(".", "/")
    if old_p.is_dir():
        src, dst = old_p, new_p
    elif old_p.with_suffix(".py").is_file():
        src, dst = old_p.with_suffix(".py"), new_p.with_suffix(".py")
    else:
        print(f"  (no package dir or module at {old_p.relative_to(root)})", file=report)
        return False
    if dst.exists() and src.is_dir() and dst.is_dir():
        # Ignored files (``__pycache__``, ``node_modules``) stay behind: they are
        # rebuilt at the destination and would only collide there.
        files = sorted(_files(src))
        collisions = [
            dst / path.relative_to(src)
            for path in files
            if (dst / path.relative_to(src)).exists()
            or (dst / path.relative_to(src)).is_symlink()
        ]
        if collisions:
            for collision in collisions:
                print(
                    f"  Error: {collision.relative_to(root)} already exists",
                    file=errors,
                )
            return False
        for path in files:
            target = dst / path.relative_to(src)
            print(
                f"  {path.relative_to(root)} -> {target.relative_to(root)}",
                file=report,
            )
            if not dry_run:
                target.parent.mkdir(parents=True, exist_ok=True)
                _move(path, target, root, use_git)
        if not dry_run:
            for directory in sorted(
                (path for path in (src, *src.rglob("*")) if path.is_dir()),
                reverse=True,
            ):
                if not any(directory.iterdir()):
                    directory.rmdir()
        return True
    if dst.exists():
        print(f"  Error: {dst.relative_to(root)} already exists", file=errors)
        return False
    print(f"  {src.relative_to(root)} -> {dst.relative_to(root)}", file=report)
    if not dry_run:
        dst.parent.mkdir(parents=True, exist_ok=True)
        _move(src, dst, root, use_git)
    return True


def update_symlinks(
    root: Path,
    old: str,
    new: str,
    dry_run: bool,
    rename_leaf: bool,
    *,
    report: TextIO,
) -> int:
    """Retarget symlinks pointing at the old package.

    The target is always rewritten. The symlink's own name is preserved unless
    ``rename_leaf`` is set -- a bin/ symlink name is a CLI command (an external
    contract), so retargeting is safe but renaming the command is opt-in.

    Args:
      root: Repo root directory to scan.
      old: Old dotted module path.
      new: New dotted module path.
      dry_run: Whether to skip retargeting.
      rename_leaf: Whether to rename the symlink's filename too.
      report: Where each retarget and rename is written.

    Returns:
      count: Number of symlinks updated.

    """
    old_dir = root / old.replace(".", "/")
    new_dir = root / new.replace(".", "/")
    # Any positive split count leaves the final component at index -1.
    # pragma: no mutate start -- alternate split counts are equivalent.
    old_leaf = old.rsplit(".", 1)[-1]
    new_leaf = new.rsplit(".", 1)[-1]
    # pragma: no mutate end
    count = 0
    for link in _files(root):
        if not link.is_symlink():
            continue
        target = link.readlink()
        link_path = Path(os.path.normpath(link))
        target_path = Path(
            os.path.normpath(target if target.is_absolute() else link.parent / target),
        )
        link_lands = _moved_path(link_path, old_dir, new_dir)
        target_lands = _moved_path(target_path, old_dir, new_dir)
        if link_lands is None and target_lands is None:
            continue
        moved_link = link_path if link_lands is None else link_lands
        moved_target = target_path if target_lands is None else target_lands
        new_target = (
            moved_target
            if target.is_absolute()
            else Path(os.path.relpath(moved_target, moved_link.parent))
        )
        print(f"  {link.relative_to(root)}: {target} -> {new_target}", file=report)
        if not dry_run:
            link.unlink()
            link.symlink_to(new_target)
        if rename_leaf and link.name == old_leaf:
            print(f"  rename: {link.name} -> {new_leaf}", file=report)
            if not dry_run:
                link.rename(link.with_name(new_leaf))
        count += 1
    return count


def find_stragglers(root: Path, old: str, post_rewrite: dict[Path, str]) -> list[str]:
    """Find stragglers.

    Args:
      root: Repo root directory to scan.
      old: Old dotted module path.
      post_rewrite: Pre-rewritten file contents from prior passes.

    Returns:
      hits: Lines (as ``file:line: text``) that still reference the old name; a
        wrapped ``from <parent> import (...)`` is reported at its first line.

    """
    patterns = [spelling.pattern for spelling in _spellings(old, old)]
    # `from <parent> import <leaf>` holds no dotted `old`, so the spellings miss
    # it; `rewrite_py` renames it where it can, and what it left is reported here.
    leaf_pat = _parent_import_pattern(old)
    candidates = set(_text_files(root))
    candidates.update(
        path
        for path in post_rewrite
        if path.is_relative_to(root) and not _in_sessions(path)
    )
    hits: list[str] = []
    for path in sorted(candidates):
        if path in post_rewrite:
            text = post_rewrite[path]
        else:
            try:
                text = path.read_text()
            except (UnicodeDecodeError, OSError):
                continue
        lines = text.split("\n")
        numbers = {
            i
            for i, line in enumerate(lines)
            if any(pattern.search(line) for pattern in patterns)
        }
        if leaf_pat:
            numbers.update(
                text[: match.start()].count("\n") for match in leaf_pat.finditer(text)
            )
        rel = path.relative_to(root)
        hits.extend(f"{rel}:{i + 1}: {lines[i].strip()}" for i in sorted(numbers))
    return hits


def scope_warning(*, root: Path, source: str, repo: Path) -> str:
    """Warn when the rewrite scope is narrower than the repo, else ``""``.

    ``--root`` defaults to the SOURCE PACKAGE DIR, which rewrites the package's
    own files and nothing else -- every external consumer keeps importing the
    old path and the break surfaces later as an ImportError. The file list a
    narrow run prints looks perfectly plausible, so the operator cannot infer
    the gap; say it out loud.

    Args:
      root: Actual rewrite scope passed by the user.
      source: Old dotted module path being renamed.
      repo: Git repository root.

    Returns:
      result: Warning message if scope is narrower than repo root; empty string
        if they match.

    """
    if root.resolve() == repo.resolve():
        return ""
    return (
        f"WARNING: rewrite scope is {root}, not the repo root. External "
        f"consumers of {source} will NOT be updated and will fail to import. "
        f"Re-run with --root {repo} to update the whole repo."
    )


def adjust_parents(
    package: Path,
    files: list[Path],
    delta: int,
    dry_run: bool,
    *,
    report: TextIO,
) -> int:
    """Shift file-anchored ``.parents[N]`` that reach past the moved package.

    ``_CWD`` (defined as ``Path(__file__).resolve().parent``) and
    ``Path(__file__).resolve()`` pin where an index starts, so whether it lands
    inside the package or beyond it is decidable: a target beyond the package
    root sits ``delta`` levels further away after the move, one inside does not.
    Other anchors stay for ``parents_sites`` to report.

    Args:
      package: The package directory after the move.
      files: Moved Python files, relative to ``package``.
      delta: How many levels deeper the package now sits.
      dry_run: Whether to skip writing changes.
      report: Where each changed file's line count is written.

    Returns:
      count: Number of lines changed.

    """
    count = 0
    for relative in files:
        path = package / relative
        text = path.read_text()
        depth = len(relative.parent.parts)

        def shift(match: re.Match[str], *, start: int, depth: int = depth) -> str:
            index = int(match.expand(r"\g<index>"))
            if index < depth + start:
                return match.expand(r"\g<0>")
            return f"{match.expand(r'\g<anchor>')}.parents[{index + delta}]"

        new_text = _FILE_PARENTS.sub(partial(shift, start=1), text)
        if _CWD_DEFINITION.search(new_text):
            new_text = _CWD_PARENTS.sub(partial(shift, start=0), new_text)
        # pragma: no mutate start -- a shift never adds a line, so strictness is moot.
        changed = sum(
            old_line != new_line
            for old_line, new_line in zip(
                text.splitlines(),
                new_text.splitlines(),
                strict=True,
            )
        )
        # pragma: no mutate end
        if changed:
            print(f"  {relative}: {changed} line(s)", file=report)
            count += changed
            if not dry_run:
                path.write_text(new_text)
    return count


def parents_sites(package: Path) -> list[str]:
    """Return ``file:line: text`` for ``.parents[N]`` inside ``package``.

    A move that changes directory depth silently invalidates these: a
    repo-root computation needs N adjusted, a within-package one does not. No
    rewrite can tell them apart, so they are reported for a human to read.

    Args:
      package: Moved package directory to scan.

    Returns:
      sites: Lines with ``.parents[N]`` calls that may need manual review.

    """
    if not package.is_dir():
        return []
    sites: list[str] = []
    for row in grep(
        package,
        Query(pattern=r"\.parents\[\d+\]", glob="*.py", output_mode="content"),
    ):
        path, number, line = row.split(":", 2)
        sites.append(f"{path}:{number}: {line.strip()}")
    return sites


def main(argv: list[str] | None = None) -> int:
    """Run the program; return the process exit code.

    Args:
      argv: Command-line arguments; the process's by default.

    Returns:
      result: Process exit code (0 on success).

    """
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_arguments(parser)
    flags = cast(Flags, parser.parse_args(argv))

    repo = git_root() or Path.cwd()
    if flags.root:
        root = Path(flags.root).resolve()
    else:
        root = repo / flags.source.replace(".", "/")
        if not root.is_dir():
            root = repo
    old, new = flags.source, flags.dest
    tag = "[dry run] " if flags.dry_run else ""
    post_rewrite: dict[Path, str] = {}

    print(f"{tag}{old} -> {new} (root: {root})\n")
    if scope := scope_warning(root=root, source=old, repo=repo):
        print(f"{scope}\n")
    if flags.use_git and not _git_tracked(repo / old.replace(".", "/"), repo):
        pass  # Untracked source: rename_pkg already falls back to a plain move.
    elif flags.use_git:
        print(
            "NOTE: the move is staged with `git mv` in a SHARED worktree; "
            "confirm before moving files you do not own.\n",
        )

    print("Rewrite Python files:")
    n_imports, n_strings = rewrite_py(
        root,
        old,
        new,
        flags.dry_run,
        post_rewrite,
        report=sys.stdout,
    )

    print("\nRewrite configs:")
    n_cfg = rewrite_cfg(root, old, new, flags.dry_run, post_rewrite, report=sys.stdout)

    print("\nUpdate symlinks:")
    n_links = update_symlinks(
        root,
        old,
        new,
        flags.dry_run,
        flags.rename_symlinks,
        report=sys.stdout,
    )

    print("\nRename package:")
    old_dir, new_dir = root / old.replace(".", "/"), root / new.replace(".", "/")
    moving = [
        path.relative_to(old_dir) for path in _files(old_dir) if path.suffix == ".py"
    ]
    if rename_pkg(
        root,
        old,
        new,
        flags.dry_run,
        flags.use_git,
        report=sys.stdout,
        errors=sys.stderr,
    ):
        print("\nAdjust .parents[N] past the package:")
        adjust_parents(
            old_dir if flags.dry_run else new_dir,
            moving,
            new.count(".") - old.count("."),
            flags.dry_run,
            report=sys.stdout,
        )

    print(
        f"\n{tag}{n_imports} imports + {n_strings} other refs + {n_cfg} config refs + {n_links} symlinks rewritten.",
    )

    # pragma: no mutate start -- equal roots produce the same joined path.
    moved = (
        root / new.replace(".", "/") if root != repo else repo / new.replace(".", "/")
    )
    # pragma: no mutate end
    if (depth_sites := parents_sites(moved)) and old.count(".") != new.count("."):
        print(
            f"\nREVIEW: the move changed directory depth and these "
            f".parents[N] sites may need N adjusted ({len(depth_sites)}):",
        )
        for site in depth_sites[:20]:
            print(f"  {site}")
        if len(depth_sites) > 20:
            print(f"  ... and {len(depth_sites) - 20} more")

    leftover = find_stragglers(root, old, post_rewrite)
    if leftover:
        print(f"\nRemaining references ({len(leftover)}):")
        for s in leftover[:20]:
            print(f"  {s}")
        if len(leftover) > 20:
            print(f"  ... and {len(leftover) - 20} more")
    return 0


class Flags(Protocol):
    """Parsed command-line flags."""

    source: str
    dest: str
    root: str
    dry_run: bool
    use_git: bool
    rename_symlinks: bool


# ``.gitignore``d trees (``.venv``, caches, ``node_modules``) are never source.
# Hidden ``.sagent/skills`` docs ARE source a rename must update, so hidden
# entries are walked; session transcripts are not: rewriting them falsifies
# history.
def _files(root: Path, patterns: tuple[str, ...] = ("*",)) -> list[Path]:
    """Return the kept files under ``root`` whose name matches any of ``patterns``."""
    # A dry run names a destination that does not exist yet.
    if not root.is_dir():
        return []
    return [
        path
        for path in walk.files(root, hidden=True)
        if not _in_sessions(path)
        and any(fnmatch(path.name, pattern) for pattern in patterns)
    ]


def _text_files(root: Path) -> list[Path]:
    """Return the kept files under ``root`` that are not symlinks.

    A symlink's text is its target's, which the passes read on their own; read
    through the link, the target is rewritten or reported twice.
    """
    return [path for path in _files(root) if not path.is_symlink()]


def _moved_path(path: Path, old_dir: Path, new_dir: Path) -> Path | None:
    """Return where ``path`` lands when package ``old_dir`` or its module moves."""
    if path.is_relative_to(old_dir):
        return new_dir / path.relative_to(old_dir)
    if path == old_dir.with_suffix(".py"):
        return new_dir.with_suffix(".py")
    return None


def _in_sessions(path: Path) -> bool:
    return "/.sagent/sessions/" in f"/{path.as_posix()}/"


def _has_python_shebang(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            first = f.readline(256)
    except OSError:
        return False
    return first.startswith(b"#!") and b"python" in first


def _move(src: Path, dst: Path, root: Path, use_git: bool) -> None:
    """Rename via ``git mv`` (staged) unless disabled or the source is untracked."""
    if use_git and _git_tracked(src, root):
        subprocess.run(  # noqa: S603 -- no shell; fixed git argv.
            ("git", "-C", str(root), "mv", str(src), str(dst)),  # noqa: S607 -- ``git`` on PATH.
            check=True,
        )
        return
    shutil.move(str(src), str(dst))


def _git_tracked(path: Path, root: Path) -> bool:
    return (
        subprocess.run(  # noqa: S603 -- no shell; fixed git argv.
            ("git", "-C", str(root), "ls-files", "--error-unmatch", str(path)),  # noqa: S607 -- ``git`` on PATH.
            capture_output=True,
            check=False,
        ).returncode
        == 0
    )


def _parent_import_pattern(old: str) -> re.Pattern[str] | None:
    """Match ``from <parent> import ... <leaf>`` of module ``old``, wrapped lists too."""
    parent, _, leaf = old.rpartition(".")
    if not parent:
        return None
    return re.compile(
        rf"^[ \t]*from[ \t]+{re.escape(parent)}[ \t]+import[ \t]+"
        rf"(?:\([^)]*?|[^#\n]*?)\b{re.escape(leaf)}\b",
        re.MULTILINE,
    )


def _print_changes(relative: Path, before: str, after: str, *, report: TextIO) -> None:
    """Print each changed line of ``before`` beside the lines that replace it."""
    old_lines, new_lines = before.split("\n"), after.split("\n")
    matcher = difflib.SequenceMatcher(None, old_lines, new_lines)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        for i, line in itertools.zip_longest(range(i1, i2), new_lines[j1:j2]):
            if i is not None:
                print(f"  {relative}:{i + 1}: {old_lines[i].strip()}", file=report)
            if line is not None:
                print(f"    -> {line.strip()}", file=report)


class _Edit(NamedTuple):
    start: int
    end: int
    text: str


# Where the import binds the leaf itself and the leaf changes, its uses are renamed too.
# A file that binds the old leaf any other way, or already uses the new one, is left as
# it is for the straggler report.
def _rename_parent_import(text: str, old: str, new: str) -> tuple[str, int, int]:
    """Rewrite ``from <parent> import <leaf>`` of module ``old`` to name ``new``."""
    parent, _, leaf = old.rpartition(".")
    new_parent, _, new_leaf = new.rpartition(".")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text, 0, 0
    imports = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and node.module == parent
        and any(alias.name == leaf for alias in node.names)
    ]
    # A leaf moved to the top level has no parent to import it from.
    if not imports or not new_parent:
        return text, 0, 0
    uses = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == leaf
    ]
    if leaf == new_leaf or all(
        alias.asname is not None
        for node in imports
        for alias in node.names
        if alias.name == leaf
    ):
        uses = list[ast.Name]()
    elif not _renames_safely(text, tree, imports, leaf=leaf, new_leaf=new_leaf):
        return text, 0, 0
    lines = text.encode().splitlines(keepends=True)
    starts = [0, *itertools.accumulate(map(len, lines))]
    edits = [_import_edit(node, lines, starts, old=old, new=new) for node in imports]
    edits += [
        _Edit(
            starts[node.lineno - 1] + node.col_offset,
            starts[node.lineno - 1] + node.col_offset + len(leaf.encode()),
            new_leaf,
        )
        for node in uses
    ]
    data = text.encode()
    for edit in sorted(edits, reverse=True):
        data = data[: edit.start] + edit.text.encode() + data[edit.end :]
    return data.decode(), len(imports), len({node.lineno for node in uses})


# Tokens the tree does not explain (an argument, an assignment target, a second import,
# a ``global``) are other bindings, and a ``new_leaf`` token that is not an attribute
# would collide with the renamed uses.
def _renames_safely(
    text: str,
    tree: ast.Module,
    imports: list[ast.ImportFrom],
    *,
    leaf: str,
    new_leaf: str,
) -> bool:
    """Return whether every ``leaf`` token is these imports or a use they bind."""
    tokens = Counter(
        token.string
        for token in tokenize.generate_tokens(io.StringIO(text).readline)
        if token.type == tokenize.NAME
    )
    nodes = list(ast.walk(tree))
    loads = sum(
        isinstance(node, ast.Name)
        and node.id == leaf
        and isinstance(node.ctx, ast.Load)
        for node in nodes
    )
    attributes = Counter(node.attr for node in nodes if isinstance(node, ast.Attribute))
    imported = sum(alias.name == leaf for node in imports for alias in node.names)
    return (
        tokens[leaf] == loads + attributes[leaf] + imported
        and tokens[new_leaf] == attributes[new_leaf]
    )


# The parent's other names stay with it; a leaf moving to another parent gets a
# statement of its own, on its own line where the import began one.
def _import_edit(
    node: ast.ImportFrom,
    lines: list[bytes],
    starts: list[int],
    *,
    old: str,
    new: str,
) -> _Edit:
    """Return the edit importing ``new`` where ``node`` imports ``old``'s leaf."""
    parent, _, leaf = old.rpartition(".")
    new_parent, _, new_leaf = new.rpartition(".")
    groups = [
        (
            parent,
            [
                (new_leaf if alias.name == leaf else alias.name, alias.asname)
                for alias in node.names
            ],
        ),
    ]
    if new_parent != parent:
        groups = [
            (parent, [(a.name, a.asname) for a in node.names if a.name != leaf]),
            (new_parent, [(new_leaf, a.asname) for a in node.names if a.name == leaf]),
        ]
    statements = [
        f"from {module} import "
        + ", ".join(
            name if asname is None else f"{name} as {asname}" for name, asname in group
        )
        for module, group in groups
        if group
    ]
    assert isinstance(node.end_lineno, int)
    assert isinstance(node.end_col_offset, int)
    prefix = lines[node.lineno - 1][: node.col_offset].decode()
    separator = "; " if prefix.strip() else f"\n{prefix}"
    return _Edit(
        starts[node.lineno - 1] + node.col_offset,
        starts[node.end_lineno - 1] + node.end_col_offset,
        separator.join(statements),
    )


def _add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register flags on ``parser``."""
    parser.add_argument("source", help="Old dotted module path (e.g. pkg.lib.foo)")
    parser.add_argument("dest", help="New dotted module path (e.g. pkg.lib.bar)")
    parser.add_argument(
        "--root",
        default="",
        help="Rewrite scope (default: source package dir). Pass repo root to update external consumers too.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--no-git",
        dest="use_git",
        action="store_false",
        help="Move files with shutil instead of the default staged git mv.",
    )
    parser.add_argument(
        "--rename-symlinks",
        action="store_true",
        help="Also rename a matching symlink's leaf (default: retarget only, "
        "preserving the symlink name as a stable CLI command).",
    )


# Dotted (``a.b``), slashed (``a/b``, also after ``/`` as in ``~/src/a/b``), regex-
# escaped (``a\.b``) and quoted path segments (``"a" / "b"``, ``'a', 'b'``) all name the
# same package, so a rename must change them alike.
def _spellings(old: str, new: str) -> tuple[_Spelling, ...]:
    """Return each way a line can name module ``old``, with its ``new`` form."""
    old_parts, new_parts = old.split("."), new.split(".")

    def joined(match: re.Match[str]) -> str:
        quote, separator = match.expand(r"\g<q>"), match.expand(r"\g<sep>")
        return quote + (quote + separator + quote).join(new_parts) + quote

    segments = (
        (
            _Spelling(
                re.compile(
                    rf"(?P<q>[\"']){re.escape(old_parts[0])}(?P=q)(?P<sep>\s*[/,]\s*)"
                    rf"(?P=q){'(?P=q)(?P=sep)(?P=q)'.join(map(re.escape, old_parts[1:]))}(?P=q)",
                ),
                joined,
            ),
        )
        if len(old_parts) > 1
        else ()
    )
    return (
        _Spelling(re.compile(rf"\b{re.escape(old)}\b"), _constant(new)),
        _Spelling(
            re.compile(rf"(?<!\w){re.escape('/'.join(old_parts))}(?!\w)"),
            _constant("/".join(new_parts)),
        ),
        _Spelling(
            re.compile(rf"(?<!\w){re.escape(r'\.'.join(old_parts))}(?!\w)"),
            _constant(r"\.".join(new_parts)),
        ),
        *segments,
    )


def _constant(text: str) -> Callable[[re.Match[str]], str]:
    def replace(_: re.Match[str]) -> str:
        return text

    return replace


def _respell(line: str, spellings: tuple[_Spelling, ...]) -> str:
    for spelling in spellings:
        line = spelling.pattern.sub(spelling.replace, line)
    return line
