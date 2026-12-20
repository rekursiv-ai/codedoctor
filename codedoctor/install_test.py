"""Repository setup preserves existing policy and is repeatable."""

from __future__ import annotations

from typing import TYPE_CHECKING

import shutil
import subprocess
import tomllib

from ruamel.yaml import YAML
from treekle import MutablePlainTree, from_plain, json_loads

import pytest
import rignore
import tomlkit
import yaml

from codedoctor import codegraph, install, policy


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def test_project_config_creates_a_virtual_project() -> None:
    text = install.project_config("", name="--A new.repo--")
    document = tomllib.loads(text)
    assert document["project"] == {
        "name": "a-new-repo",
        "version": "0.1.0",
        "requires-python": ">=3.12",
        "dependencies": [],
    }
    assert document["dependency-groups"]["pre-commit"] == []
    assert document["tool"]["uv"]["package"] is False
    assert document["tool"]["codedoctor"]["lint"]["select"] == "ALL"
    assert document["tool"]["codedoctor"]["lint"]["fix"] == "ALL"
    settings = from_plain(document, dict[str, MutablePlainTree])
    tools = policy.table(settings, key="tool")
    lint = policy.table(policy.table(tools, key="codedoctor"), key="lint")
    exclusions = from_plain(lint["exclude"], list[str])
    assert any(
        "*_test.py" in spec and "assert" in spec.split("=")[1].split()
        for spec in exclusions
    )
    assert any("test_*.py" in spec for spec in exclusions)
    assert any("conftest.py" in spec for spec in exclusions)
    assert document["tool"]["uv"]["dependency-groups"]["pre-commit"] == {
        "requires-python": ">=3.12",
    }
    assert install.project_config(text, name="ignored") == text


def test_project_config_preserves_policy_and_comments() -> None:
    original = (
        '# Keep Python 3.10 support.\n[project]\nname = "old"\n'
        'requires-python = ">=3.10"\n\n[tool.ruff]\nline-length = 100\n'
        '[tool.pytest.ini_options]\npython_files = ["*_test.py"]\n'
        '[tool.uv]\ndefault-groups = ["dev"]\n'
        '[tool.uv.dependency-groups]\npre-commit = {requires-python = ">=3.13"}\n'
        '[tool.codedoctor.lint]\nselect = "digits"\nfix = ""\nexclude = ["custom.py = digits"]\n'
    )
    text = install.project_config(original, name="ignored")
    assert "# Keep Python 3.10 support." in text
    assert tomllib.loads(text)["tool"]["ruff"]["line-length"] == 100
    assert tomllib.loads(text)["tool"]["codedoctor"]["lint"]["select"] == "digits"
    assert tomllib.loads(text)["project"]["requires-python"] == ">=3.10"
    assert tomllib.loads(text)["tool"]["uv"]["dependency-groups"]["pre-commit"] == {
        "requires-python": ">=3.13",
    }


def test_project_config_accepts_interleaved_project_and_tool_tables() -> None:
    original = (
        '[project]\nname = "consumer"\nrequires-python = ">=3.12"\n'
        "[tool.ruff]\nline-length = 100\n"
        '[build-system]\nrequires = ["hatchling"]\n'
        '[project.scripts]\nconsumer = "consumer:main"\n'
        '[tool.ty.rules]\nall = "warn"\n'
        '[tool.ruff.lint]\nselect = ["ALL"]\n'
    )
    configured = install.project_config(original, name="ignored")
    parsed = tomllib.loads(configured)
    assert parsed["project"]["scripts"] == {"consumer": "consumer:main"}
    assert parsed["tool"]["ruff"]["line-length"] == 100
    assert parsed["tool"]["ruff"]["lint"]["select"] == ["ALL"]
    assert install.project_config(configured, name="ignored") == configured


def test_project_config_keeps_pytest_discovery_defaults() -> None:
    text = install.project_config('[project]\nname = "demo"\n', name="demo")
    config = tomllib.loads(text)
    defaults = tomllib.loads(tomlkit.dumps(policy.defaults(name="demo")))
    assert config["tool"]["pytest"] == defaults["pytest"]
    assert policy.overrides(tomlkit.parse(text)) == ()


@pytest.mark.parametrize("requires_python", ["", 'requires-python = ">=3.10"\n'])
def test_project_config_uses_directory_for_dynamic_project_name(
    requires_python: str,
    tmp_path: Path,
) -> None:
    original = '[project]\ndynamic = ["name"]\n' + requires_python
    text = install.project_config(original, name=tmp_path.name)
    config = tomllib.loads(text)
    assert config["project"] == tomllib.loads(original)["project"]
    assert config["tool"]["codedoctor"]["lint"]["set"] == [
        f"import-alias.first-party={tmp_path.name.replace('-', '_')}",
        "test-footer.runner=codedoctor.lib.testing.runner",
        f"userdirs-namespace.namespace={tmp_path.name}",
    ]
    version = "3.10" if requires_python else "3.12"
    assert config["tool"]["ty"]["environment"]["python-version"] == version
    path = tmp_path / "pyproject.toml"
    path.write_text(text)
    assert install.current(tmp_path)


def test_hook_config_preserves_existing_hooks_and_comments() -> None:
    original = (
        "# Custom checks stay.\ndefault_stages: [manual]\nrepos:\n"
        "  - repo: local\n    hooks:\n      - id: custom\n"
        "        name: custom\n        entry: custom\n        language: system\n"
    )
    configured = install.hook_config(original)
    assert configured.startswith(original)
    document = from_plain(yaml.safe_load(configured), dict[str, object])
    repos = from_plain(document["repos"], list[dict[str, object]])
    hooks = [
        hook
        for repo in repos[1:]
        for hook in from_plain(repo["hooks"], list[dict[str, object]])
    ]
    ids = [hook["id"] for hook in hooks]
    assert "ty-check-spool" in ids
    assert "ty-check" in ids
    assert "pytest-spool" in ids
    assert "pytest" in ids
    assert "pytest-global" in ids
    assert all("stages" in hook for hook in hooks)
    assert install.hook_config(configured) == configured


@pytest.mark.parametrize("notebooks", [None, False, True])
def test_hook_config_creates_valid_empty_config(notebooks: bool | None) -> None:
    text = (
        install.hook_config("")
        if notebooks is None
        else install.hook_config("", notebooks=notebooks)
    )
    assert "repos:" in text
    assert "uv --quiet run --frozen --group pre-commit" in text
    assert "loop." not in text
    assert "loop/" not in text
    assert "--no-fix" not in text
    assert "format --check" not in text
    config = from_plain(yaml.safe_load(text), dict[str, object])
    repos = from_plain(config["repos"], list[dict[str, object]])
    hooks = [
        hook
        for repo in repos
        for hook in from_plain(repo["hooks"], list[dict[str, object]])
    ]
    ids = {hook["id"] for hook in hooks}
    assert ids & {"nbstripout", "jupytext-sync"} == (
        {"nbstripout", "jupytext-sync"} if notebooks is True else set()
    )
    assert {
        "end-of-file-fixer",
        "trailing-whitespace",
        "check-added-large-files",
        "check-merge-conflict",
        "check-yaml",
        "check-toml",
        "actionlint",
        "uv-lock",
        "codedoctor-lint",
        "typos",
        "ruff-check",
        "ruff-format",
        "biome-check",
        "cargo-fmt",
        "cargo-clippy",
        "codegraph-sync",
        "ty-check",
        "pyrefly-check",
        "basedpyright",
        "mutation",
        "coverage-floor",
        "ty-check-global",
        "pyrefly-check-global",
        "pytest-global",
        "pytest-slow-global",
        "pytest-ci-smoke-global",
        "pytest-integration-global",
    } <= ids
    assert (
        not {
            "check-export-leaks",
            "check-export-leaks-spool",
            "check-copybarista-pr-text",
        }
        & ids
    )
    ruff = [hook for hook in hooks if hook["id"] in {"ruff-check", "ruff-format"}]
    assert [hook["id"] for hook in ruff] == ["ruff-format", "ruff-check", "ruff-format"]
    assert ruff[1]["args"] == ["--fix", "--extend-select", "COM812"]
    checker = next(hook for hook in hooks if hook["id"] == "ty-check")
    assert checker["entry"] == (
        "uv --quiet run --frozen --group pre-commit python -m codedoctor typecheck ty-check"
    )
    assert config["fail_fast"] is False
    assert config["default_stages"] == ["pre-commit"]
    assert config["default_install_hook_types"] == ["pre-commit"]
    assert install.hook_config(text, notebooks=bool(notebooks)) == text


@pytest.mark.parametrize(
    "original",
    [
        "repos: []\n",
        "# Just a comment.\n",
        "fail_fast: true\n",
        "{}\n",
        "{fail_fast: true,}\n",
        "repos: [{repo: local, hooks: []},]\n",
        "repos: [{repo: local, hooks: [{id: custom, entry: custom, language: system, name: custom}]}]\n",
        "repos:\n- repo: local\n  hooks: []\nfail_fast: true\n",
        "repos: [{repo: local}]\n",
        "repos:\n- repo: local\n",
        "\n# Keep the leading blank line.\nfail_fast: true\n\n",
        "\n# Keep the leading blank line.\nrepos:\n- repo: local\n  hooks: []\n\n",
    ],
)
def test_hook_config_accepts_empty_repositories(original: str) -> None:
    text = install.hook_config(original)
    configured = from_plain(YAML(typ="safe", pure=True).load(text), dict[str, object])
    assert "repos" in configured
    assert install.hook_config(text) == text
    assert "ty-check-spool" in text
    if original.startswith("\n"):
        assert text.startswith(original.rstrip() + "\n")
        assert "\n\n\n" not in text


@pytest.mark.parametrize(
    "original",
    [
        "repos: broken\n",
        "repos: null\n",
        "repos: [\n",
        "[]\n",
        # A key that is no string: YAML refuses it, never Python.
        "repos:\n- repo: local\n  ? [a]\n  : b\n  hooks: []\n",
    ],
)
def test_hook_config_rejects_invalid_config(original: str) -> None:
    with pytest.raises((ValueError, yaml.YAMLError)):
        install.hook_config(original)


@pytest.mark.parametrize(
    ("original", "expected"),
    [
        (
            "\nfail_fast: true\n\n",
            "\nfail_fast: true\nrepos:\n  - hooks: []\n    repo: local\n",
        ),
        (
            "\nrepos:\n- repo: old\n  hooks: []\n\n",
            "\nrepos:\n- repo: old\n  hooks: []\n- hooks: []\n  repo: local\n",
        ),
    ],
)
def test_appending_repositories_preserves_leading_whitespace(
    original: str,
    expected: str,
) -> None:
    assert (
        install._append_repos(original, repos=[{"repo": "local", "hooks": []}])
        == expected
    )


def test_hook_config_takes_the_packaged_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults: list[dict[str, object]] = [
        {
            "repo": "checks",
            "rev": "v1",
            "hooks": [{"id": "size", "args": ["--maxkb=800", "--enforce-all"]}],
        },
    ]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    original = (
        "repos:\n- repo: checks\n  rev: v1\n  hooks:\n"
        "  - id: size\n    args: [--maxkb=5000, --enforce-all]\n"
    )
    configured = install.hook_config(original)
    assert yaml.safe_load(configured) == {"repos": defaults}
    assert install.hook_config(configured) == configured


def _repo_hook_ids(text: str) -> list[tuple[object, list[str]]]:
    """Return each repository and its hook ids, in file order."""
    config = from_plain(yaml.safe_load(text), dict[str, MutablePlainTree])
    return [
        (
            repo["repo"],
            [hook["id"] for hook in from_plain(repo["hooks"], list[dict[str, str]])],
        )
        for repo in from_plain(config["repos"], list[dict[str, MutablePlainTree]])
    ]


@pytest.mark.parametrize(
    ("original", "kept"),
    [
        # An older release's config lacks `b`, so it is appended after `c`.
        (
            (
                "repos:\n- repo: local\n  hooks:\n  - id: a\n"
                "- repo: mine\n  hooks:\n  - id: m\n"
                "# About c.\n- repo: local\n  hooks:\n  - id: c\n"
            ),
            "# About c.\n- repo: local\n  hooks:\n  - id: c\n",
        ),
        # The project holds `b` last.
        (
            (
                "repos:\n- repo: local\n  hooks:\n  - id: a\n"
                "- repo: mine\n  hooks:\n  - id: m\n"
                "# About c.\n- repo: local\n  hooks:\n  - id: c\n"
                "- repo: local\n  hooks:\n  - id: b\n"
            ),
            "# About c.\n- repo: local\n  hooks:\n  - id: c\n",
        ),
        # The first repository moves, and the file ends without a newline.
        (
            (
                "\n# Lead.\nrepos:\n  # About b.\n  - repo: local\n    hooks:\n      - id: b\n"
                "  - repo: mine\n    hooks:\n      - id: m\n"
                "  - repo: local\n    hooks:\n      - id: a\n"
                "  - repo: local\n    hooks:\n      - id: c"
            ),
            (
                "\n# Lead.\nrepos:\n  - repo: local\n    hooks:\n      - id: a\n"
                "  - repo: mine\n    hooks:\n      - id: m\n"
                "  # About b.\n  - repo: local\n    hooks:\n      - id: b\n"
            ),
        ),
    ],
)
def test_hook_config_puts_owned_repositories_in_the_packaged_order(
    original: str,
    kept: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults: list[dict[str, object]] = [
        {"repo": "local", "hooks": [{"id": hook}]} for hook in ("a", "b", "c")
    ]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    configured = install.hook_config(original)
    assert _repo_hook_ids(configured) == [
        ("local", ["a"]),
        ("mine", ["m"]),
        ("local", ["b"]),
        ("local", ["c"]),
    ]
    assert kept in configured
    assert configured.endswith("\n")
    assert "\n\n" not in configured
    assert install.hook_config(configured) == configured


def test_hook_config_ranks_each_occurrence_of_a_repeated_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults: list[dict[str, object]] = [
        {"repo": "local", "hooks": [{"id": hook}]} for hook in ("a", "b", "a", "a")
    ]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    original = "repos:\n" + "".join(
        f"- repo: local\n  hooks:\n  - id: {hook}\n" for hook in ("a", "a", "b", "a")
    )
    assert _repo_hook_ids(install.hook_config(original)) == [
        ("local", [hook]) for hook in ("a", "b", "a", "a")
    ]


def test_a_flow_style_repository_keeps_its_place() -> None:
    """Only block-style repositories move: a flow one has no lines of its own."""
    expected: list[dict[str, object]] = [
        {"repo": "a", "hooks": [{"id": "x"}]},
        {"repo": "b", "hooks": [{"id": "y"}]},
    ]
    original = "repos:\n- {repo: b, hooks: [{id: y}]}\n- repo: a\n  hooks:\n  - id: x\n"
    assert install._order_owned_repos(original, expected=expected) == original


def test_a_replaced_hook_keeps_its_field_order_and_long_lines() -> None:
    entry = "uv run python -m codedoctor lint" + " --flag" * 20
    expected: list[dict[str, object]] = [
        {
            "repo": "local",
            "hooks": [{"id": "b", "name": "b", "entry": entry, "args": ["--x", "--y"]}],
        },
    ]
    original = "repos:\n- repo: local\n  hooks:\n  - id: b\n    name: old\n"

    replaced = install._replace_owned_hooks(original, expected=expected)

    assert replaced == (
        "repos:\n- repo: local\n  hooks:\n  - id: b\n    name: b\n"
        f"    entry: {entry}\n    args:\n    - --x\n    - --y\n"
    )


@pytest.mark.parametrize("flow", [False, True])
@pytest.mark.parametrize(
    "prefix",
    ["uv run", "uv --quiet run --frozen --group pre-commit"],
)
def test_hook_config_upgrades_stage_commands(
    monkeypatch: pytest.MonkeyPatch,
    flow: bool,
    prefix: str,
) -> None:
    hooks: list[dict[str, object]] = [
        {
            "id": "codedoctor-lint",
            "name": "codedoctor-lint",
            "entry": "uv run python -m codedoctor lint",
            "language": "system",
        },
        {"id": "codegraph-sync", "entry": "uv run python -m codedoctor codegraph-sync"},
        {"id": "pytest", "entry": "uv run python -m codedoctor testing pytest"},
    ]
    for hook in hooks:
        hook["entry"] = from_plain(hook["entry"], str).replace("uv run", prefix)
    defaults: list[dict[str, object]] = [{"repo": "local", "hooks": hooks}]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    original = (
        "# Keep this comment.\nrepos:\n- repo: local\n  hooks:\n"
        "  - &lint\n    id: houselint\n    name: houselint\n    language: system\n"
        "    entry: uv run python -m codedoctor.lint  # Keep this too.\n"
        "  - *lint\n"
        "  - id: codegraph-sync\n    entry: >-\n"
        "      uv run python -m codedoctor.affected.codegraph_sync\n"
        "  - id: pytest\n    entry: uv run python -m codedoctor.testing pytest\n"
    ).replace("uv run", prefix)
    if flow:
        original = "# Keep this comment.\n" + yaml.safe_dump(
            yaml.safe_load(original),
            default_flow_style=True,
        )
    configured = install.hook_config(original)
    expected = [{"repo": "local", "hooks": [hooks[0], hooks[0], *hooks[1:]]}]
    assert yaml.safe_load(configured) == {"repos": expected}
    assert "# Keep this comment." in configured
    assert install.hook_config(configured) == configured


@pytest.mark.parametrize("style", ["|-", ">-"])
@pytest.mark.parametrize("name", ["", "    name: Project lint\n"])
@pytest.mark.parametrize(
    ("module", "command"),
    [
        ("export_leaks.check_pr_text", "check-pr-text"),
        ("assert_isinstance", "assert-isinstance"),
    ],
)
def test_hook_migration_preserves_scalar_boundaries_and_custom_names(
    style: str,
    name: str,
    module: str,
    command: str,
) -> None:
    expected: list[dict[str, object]] = [
        {
            "hooks": [
                {"id": "unrelated"},
                {"entry": "uv run python -m codedoctor lint"},
                {"entry": f"uv run python -m codedoctor {command}"},
            ],
        },
    ]
    original = (
        f"repos:\n- hooks:\n  - id: houselint\n{name}    entry: {style}\n"
        "      uv run python -m codedoctor.lint\n"
        "    args: [--fix, '', --plugin, codedoctor.testing.listing]\n"
        f"  - id: custom\n    entry: uv run python -m codedoctor.{module}\n"
    )
    migrated = from_plain(
        yaml.safe_load(install._upgrade_hooks(original, expected=expected)),
        dict[str, object],
    )
    repos = from_plain(migrated["repos"], list[dict[str, object]])
    hooks = from_plain(repos[0]["hooks"], list[dict[str, object]])
    assert hooks[0] == {
        "id": "codedoctor-lint",
        "entry": "uv run python -m codedoctor lint",
        "args": ["--fix", "", "--plugin", "codedoctor.testing.listing"],
        **({"name": "Project lint"} if name else {}),
    }
    assert hooks[1] == {
        "id": "custom",
        "entry": f"uv run python -m codedoctor {command}",
    }


def test_hook_migration_continues_after_a_shared_node() -> None:
    expected: list[dict[str, object]] = [
        {
            "hooks": [
                {"entry": "uv run python -m codedoctor lint"},
                {"entry": "uv run python -m codedoctor testing"},
            ],
        },
    ]
    original = (
        "hooks:\n- {id: pytest, entry: uv run python -m codedoctor.testing}\n"
        "- &lint {id: houselint, entry: uv run python -m codedoctor.lint}\n- *lint\n"
    )
    migrated = install._upgrade_hooks(original, expected=expected)
    assert yaml.safe_load(migrated) == {
        "hooks": [
            {"id": "pytest", "entry": "uv run python -m codedoctor testing"},
            {"id": "codedoctor-lint", "entry": "uv run python -m codedoctor lint"},
            {"id": "codedoctor-lint", "entry": "uv run python -m codedoctor lint"},
        ],
    }


def test_hook_migration_visits_recursive_metadata_once() -> None:
    original = "metadata: &metadata {self: *metadata}\n"
    assert install._upgrade_hooks(original, expected=[]) == original


@pytest.mark.parametrize("libyaml", [False, True])
def test_hook_config_edits_in_place_with_either_yaml_parser(
    monkeypatch: pytest.MonkeyPatch,
    libyaml: bool,
) -> None:
    """Both parsers mark characters, not bytes, so ``é`` shifts no edit."""
    monkeypatch.setattr(yaml, "__with_libyaml__", libyaml)
    defaults: list[dict[str, object]] = [
        {"repo": "checks", "rev": "v2", "hooks": [{"id": "size"}]},
    ]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    compose = yaml.compose
    composed: list[type[yaml.SafeLoader | yaml.CSafeLoader]] = []

    def recorded(
        stream: str,
        Loader: type[yaml.SafeLoader | yaml.CSafeLoader],  # noqa: N803 -- PyYAML's name.
    ) -> yaml.Node | None:
        composed.append(Loader)
        return compose(stream, Loader=Loader)

    monkeypatch.setattr(yaml, "compose", recorded)
    original = (
        "# Café ☕.\nrepos:\n- repo: checks\n  rev: v1\n  hooks:\n"
        "  - id: size  # Größe.\n    args: [x]\n"
    )

    configured = install.hook_config(original)

    loader = yaml.CSafeLoader if libyaml else yaml.SafeLoader
    assert install._safe_loader() is loader
    assert composed
    assert set(composed) == {loader}
    assert configured == (
        '# Café ☕.\nrepos:\n- repo: checks\n  rev: "v2"\n  hooks:\n  - id: size\n'
    )


def test_hook_config_rejects_a_hook_moved_to_another_repository() -> None:
    original = (
        "repos:\n  - repo: https://example.invalid/mine\n    rev: v1\n    hooks:\n"
        "      - id: ty-check\n        entry: different\n"
    )
    with pytest.raises(ValueError, match="ty-check"):
        install.hook_config(original)


def test_hook_config_upgrades_every_field_of_an_owned_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults: list[dict[str, object]] = [
        {
            "repo": "checks",
            "rev": "v2",
            "hooks": [
                {"id": "size", "exclude": "new", "args": ["--maxkb=800"]},
                {"id": "fmt", "name": "fmt-pre", "stages": ["pre-commit"]},
                {"id": "fmt", "name": "fmt-mid"},
                {"id": "fmt", "name": "fmt", "args": ["--check"]},
            ],
        },
    ]
    monkeypatch.setattr(install, "_hook_repos", lambda: defaults)
    original = (
        "# Keep this comment.\nrepos:\n- repo: checks\n  rev: v1  # Pinned.\n  hooks:\n"
        "  - id: size\n    exclude: |\n      old\n    args: [--maxkb=5000]\n"
        "  # Keep the project's hook.\n"
        "  - id: mine\n    entry: mine\n"
        "  - id: fmt\n    name: fmt-pre\n"
        "  - id: fmt\n    name: old-mid\n"
        "  - id: fmt\n    name: old\n"
    )

    configured = install.hook_config(original)

    # Arguments included: an older release's hook without `--check` gains it. The
    # paths a project skips are its own, so its `exclude` stays.
    assert yaml.safe_load(configured) == {
        "repos": [
            {
                "repo": "checks",
                "rev": "v2",
                "hooks": [
                    {"id": "size", "exclude": "old\n", "args": ["--maxkb=800"]},
                    {"id": "mine", "entry": "mine"},
                    {"id": "fmt", "name": "fmt-pre", "stages": ["pre-commit"]},
                    {"id": "fmt", "name": "fmt-mid"},
                    {"id": "fmt", "name": "fmt", "args": ["--check"]},
                ],
            },
        ],
    }
    assert "# Keep this comment." in configured
    assert "# Keep the project's hook." in configured
    assert install.hook_config(configured) == configured


@pytest.mark.parametrize("last", ["types:\n    - text\n", "types: [text]\n"])
def test_replacing_a_hook_ending_in_a_block_list_keeps_the_next_key(last: str) -> None:
    """A block list's end mark sits past the newline and the next line's indent."""
    expected: list[dict[str, object]] = [
        {"repo": "local", "hooks": [{"id": "b", "types": ["text"], "args": ["--x"]}]},
    ]
    original = f"repos:\n- hooks:\n  - id: b\n    {last}  repo: local\n- repo: other\n"

    replaced = install._replace_owned_hooks(original, expected=expected)

    assert yaml.safe_load(replaced) == {
        "repos": [
            {
                "hooks": [{"id": "b", "types": ["text"], "args": ["--x"]}],
                "repo": "local",
            },
            {"repo": "other"},
        ],
    }


def test_a_project_exclude_is_kept_and_a_missing_one_is_not_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected: list[dict[str, object]] = [
        {
            "repo": "checks",
            "hooks": [
                {"id": "a", "name": "new", "exclude": "pkg"},
                {"id": "b", "name": "new", "exclude": "pkg"},
            ],
        },
    ]
    original = (
        "repos:\n- repo: checks\n  hooks:\n"
        "  - id: a\n    name: old\n    exclude: mine\n"
        "  - id: b\n    name: old\n"
    )
    monkeypatch.setattr(install, "_hook_repos", lambda: expected)

    configured = install.hook_config(original)

    assert yaml.safe_load(configured) == {
        "repos": [
            {
                "repo": "checks",
                "hooks": [
                    {"id": "a", "name": "new", "exclude": "mine"},
                    {"id": "b", "name": "new"},
                ],
            },
        ],
    }
    assert install.hook_config(configured) == configured


def test_replacing_owned_hooks_skips_what_it_cannot_rewrite_in_place() -> None:
    expected: list[dict[str, object]] = [
        {
            "repo": "checks",
            "hooks": [{"id": "a", "name": "new"}, {"id": "b", "name": "new"}],
        },
    ]
    original = (
        "repos:\n"
        "- hooks: [{id: a, name: old}]\n"
        "- repo: bare\n"
        "- repo: checks\n  hooks:\n"
        "  - {id: a, name: old}\n"
        "  - id: b\n    name: old\n"
    )

    replaced = install._replace_owned_hooks(original, expected=expected)

    assert replaced == original.replace("    name: old\n", "    name: new\n")


_PACKAGED_HOOKS = """\
repos:
- repo: local
  hooks:
  - id: codedoctor-lint
    name: codedoctor lint
    entry: uv run python -m codedoctor lint
    language: system
  - id: nbstripout
    name: nbstripout
    entry: nbstripout
    language: system
  - id: jupytext-sync
    name: jupytext sync
    entry: jupytext --sync
    language: system
"""


@pytest.mark.parametrize("found_executables", [True, False])
@pytest.mark.parametrize("existing_pre_push", [True, False])
@pytest.mark.parametrize("notebooks", [None, False, True])
def test_install_locks_dependencies_then_installs_only_pre_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    found_executables: bool,
    existing_pre_push: bool,
    notebooks: bool | None,
) -> None:
    calls: list[list[str]] = []
    uv = "/tools/uv" if found_executables else "uv"
    git = "/tools/git" if found_executables else "git"
    hook_dir = tmp_path / ".git" / "hooks"
    hook_dir.mkdir(parents=True)
    pre_push = hook_dir / "pre-push"
    if existing_pre_push:
        pre_push.write_text("custom pre-push hook\n")
    ignored = tmp_path / ".gitignore"
    original_ignore = "# Keep existing rules.\ncustom/"
    ignored.write_text(original_ignore)
    original_input = '[project]\nname = "existing"\nversion = "2.0.0"\n'
    (tmp_path / "pyproject.toml").write_text(original_input)

    def run(
        argv: Sequence[str],
        *,
        cwd: Path,
        check: bool,
        capture_output: bool = False,
        text: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        assert cwd == tmp_path
        assert check
        calls.append(list(argv))
        if argv[0] == git:
            assert list(argv) == [git, "rev-parse", "--git-common-dir"]
            assert capture_output
            assert text
        elif "install" in argv:
            for name in argv[argv.index("install") + 2 :: 2]:
                path = hook_dir / name
                path.write_text(
                    "#!/bin/sh\n# pre-commit identity\n# start templated\n"
                    "old runner\n# start templated\nlegacy runner\n",
                )
                path.chmod(0o755)
        return subprocess.CompletedProcess(argv, 0, stdout=str(tmp_path / ".git"))

    def which(name: str) -> str | None:
        return f"/tools/{name}" if found_executables else None

    ensured: list[str] = []
    monkeypatch.setattr(codegraph, "install", lambda: ensured.append("codegraph"))
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(shutil, "which", which)
    # A wheel's templates, as small as tell the notebook hooks apart: the
    # repository's own are the hook and policy tests' subject, not this one's.
    packaged = tmp_path / "wheel" / "install.py"
    packaged.parent.mkdir()
    packaged.with_name("install_hooks.yaml").write_text(_PACKAGED_HOOKS)
    packaged.with_name("install_defaults.toml").write_text("[tool.ruff]\n")
    packaged.with_name("install_biome.json").write_text("{}\n")
    packaged.with_name("install_typos.toml").write_text("[default]\n")
    monkeypatch.setattr(install, "_THIS", packaged)
    monkeypatch.setattr(policy, "_THIS", packaged)
    if notebooks is None:
        install.install(tmp_path)
    else:
        install.install(tmp_path, notebooks=notebooks)
    assert ignored.is_file()
    configured_ignore = ignored.read_text()
    assert configured_ignore.startswith(original_ignore)
    assert configured_ignore != original_ignore
    original_project = (tmp_path / "pyproject.toml").read_text()
    assert original_project.startswith(original_input)
    assert (
        tomllib.loads(original_project)["tool"]["codedoctor"]["lint"]["select"] == "ALL"
    )
    original_hooks = (tmp_path / ".pre-commit-config.yaml").read_text()
    assert ("id: nbstripout" in original_hooks) == bool(notebooks)
    assert ("id: jupytext-sync" in original_hooks) == bool(notebooks)
    assert (tmp_path / "_typos.toml").read_text() == "[default]\n"
    install.install(tmp_path, notebooks=bool(notebooks))
    assert (tmp_path / "pyproject.toml").read_text() == original_project
    assert (tmp_path / ".pre-commit-config.yaml").read_text() == original_hooks
    assert ignored.read_text() == configured_ignore
    assert calls[0] == [
        uv,
        "add",
        "--group",
        "pre-commit",
        "--no-sync",
        "codedoctor[coverage,mutation,notebook]"
        if notebooks is True
        else "codedoctor[coverage,mutation]",
        "pre-commit",
        "ruff",
        "typos",
        "ty",
        "pyrefly",
        "basedpyright",
        "pytest",
        "pytest-cov",
        "pytest-timeout",
        "pytest-testmon",
        "pytest-xdist",
        "wrapt",
    ]
    assert calls[1] == [
        uv,
        "run",
        "--locked",
        "--group",
        "pre-commit",
        "pre-commit",
        "install",
        "--hook-type",
        "pre-commit",
    ]
    assert calls[2] == [git, "rev-parse", "--git-common-dir"]
    assert ensured == ["codegraph", "codegraph"]
    assert (tmp_path / "pyproject.toml").is_file()
    assert (tmp_path / ".pre-commit-config.yaml").is_file()
    if existing_pre_push:
        assert pre_push.read_text() == "custom pre-push hook\n"
    else:
        assert not pre_push.exists()
    path = hook_dir / "pre-commit"
    assert path.read_text() == (
        "#!/bin/sh\n# pre-commit identity\n"
        "exec uv run --frozen --group pre-commit pre-commit hook-impl "
        "--config=.pre-commit-config.yaml --hook-type=pre-commit "
        '--hook-dir="$(dirname "$0")" -- "$@"\n'
    )
    assert path.stat().st_mode & 0o111


@pytest.mark.parametrize(
    "backend",
    ["rignore", pytest.param("git", marks=pytest.mark.cli_git)],
)
@pytest.mark.parametrize(
    ("original_ignore", "appended", "custom_ignored"),
    [
        (
            None,
            (
                "# Codedoctor\n.testmondata*\n.codegraph/\n.coverage\n.coverage.*\n"
                ".coverage-*\n"
            ),
            False,
        ),
        (
            "",
            (
                "# Codedoctor\n.testmondata*\n.codegraph/\n.coverage\n.coverage.*\n"
                ".coverage-*\n"
            ),
            False,
        ),
        (
            "# Keep existing rules.\ncustom/",
            (
                "\n\n# Codedoctor\n.testmondata*\n.codegraph/\n.coverage\n.coverage.*\n"
                ".coverage-*\n"
            ),
            True,
        ),
        (
            "# Existing coverage rule.\r\n.coverage\r\n",
            "\n# Codedoctor\n.testmondata*\n.codegraph/\n.coverage.*\n.coverage-*\n",
            False,
        ),
        (
            ".codegraph\n/.coverage\n.coverage.*\n.coverage-*\n",
            "\n# Codedoctor\n.testmondata*\n",
            False,
        ),
        (
            ".testmondata\n.coverage\n!.coverage\n",
            (
                "\n# Codedoctor\n.testmondata*\n.codegraph/\n.coverage\n.coverage.*\n"
                ".coverage-*\n"
            ),
            False,
        ),
        ("**/.codegraph/\n.testmondata*\n.coverage\n.coverage[.-]*\n", "", False),
        (
            "/**/.codegraph/\n.testmondata*\n.coverage\n.coverage.*\n.coverage-*\n",
            "",
            False,
        ),
        (
            (
                ".testmondata\n.testmondata-shm\n.testmondata-wal\n.codegraph/\n.coverage\n"
                ".coverage.w*\n.coverage-journal\n"
            ),
            "\n# Codedoctor\n.testmondata*\n.coverage.*\n.coverage-*\n",
            False,
        ),
        (
            (
                ".testmondata*\n!.testmondata-keep\n.codegraph/\n.coverage\n.coverage.*\n"
                ".coverage-*\n"
            ),
            "\n# Codedoctor\n.testmondata*\n",
            False,
        ),
    ],
)
def test_git_ignores_generated_state_without_hiding_source(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    original_ignore: str | None,
    appended: str,
    custom_ignored: bool,
    backend: str,
) -> None:
    """Only rules the existing file does not already cover are appended."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    ignored = tmp_path / ".gitignore"
    if original_ignore is not None:
        ignored.write_bytes(original_ignore.encode())
    install._update_gitignore(tmp_path)
    configured = ignored.read_bytes()
    assert configured == ((original_ignore or "") + appended).encode()
    generated = {
        ".testmondata",
        ".testmondata-wal",
        ".codegraph/index.db",
        ".coverage",
        ".coverage.worker.123",
        ".coverage-journal",
    }
    paths = [
        *sorted(generated),
        ".coveragerc",
        ".codegraph.py",
        "app.py",
        "custom/file.txt",
    ]
    for name in paths:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    if backend == "git":
        git = shutil.which("git")
        assert git is not None
        subprocess.run(  # noqa: S603 -- Git resolved from PATH; fixed arguments.
            [git, "init", "--quiet"],
            cwd=tmp_path,
            check=True,
        )
        result = subprocess.run(  # noqa: S603 -- Git resolved from PATH; fixture paths on stdin.
            [git, "check-ignore", "--no-index", "--stdin"],
            cwd=tmp_path,
            input="\n".join(paths) + "\n",
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        excluded = set(result.stdout.splitlines())
    else:
        visible = set(
            rignore.walk(
                tmp_path,
                ignore_hidden=False,
                require_git=False,
                read_parents_ignores=False,
                read_global_git_ignore=False,
                read_git_exclude=False,
                read_ignore_files=False,
            ),
        )
        excluded = {name for name in paths if tmp_path / name not in visible}
    assert excluded == generated | ({"custom/file.txt"} if custom_ignored else set())
    install._update_gitignore(tmp_path)
    assert ignored.read_bytes() == configured


@pytest.mark.parametrize(
    ("lines", "rule", "covered"),
    [
        ([], "x", False),
        (["x"], "x", True),
        (["x "], "x", True),
        (["x\t"], "x", False),
        (["xX"], "x", False),
        (["#x"], "#x", False),
        (["", "x"], "x", True),
        (["x/"], "x", False),
        (["x/"], "x/", True),
        (["/x", "**/y"], "y", True),
        (["x[!/]"], "xa", False),
        (["x", "!y\\z"], "x", False),
        (["x", "!y"], "x", True),
        (["x", "!x"], "x", False),
        (["x*", "!zz"], "x*", True),
        (["x*", "!xa"], "x*", False),
        ([".coverage.*", "!.cov*x"], ".coverage.*", False),
        ([".coverage.*", "!.cov*x", ".coverage.*"], ".coverage.*", True),
    ],
)
def test_a_rule_is_covered_by_the_last_line_that_decides_it(
    lines: list[str],
    rule: str,
    covered: bool,
) -> None:
    """Trailing spaces, comments, directory-only lines and re-includes, by gitignore rules.

    A re-include the matcher cannot decide (an escape, a glob sharing the
    rule's prefix) reads as uncovered: the cost is one redundant line.
    """
    assert install._covered(lines, rule=rule) is covered


@pytest.mark.parametrize(
    ("pattern", "rule", "matches"),
    [
        ("x*", "x*", True),
        ("*", "x*", True),
        ("x[.-]*", "x.*", True),
        ("x", "x*", False),
        ("x.w*", "x.*", False),
        ("x[*]", "x*", False),
        ("x?", "xa", True),
        ("x?", "x", False),
    ],
)
def test_a_pattern_matches_every_name_a_rule_matches(
    pattern: str,
    rule: str,
    matches: bool,
) -> None:
    assert install._matches_every(pattern, rule=rule) is matches


@pytest.mark.parametrize("existing", ["", "biome.json", "biome.jsonc"])
def test_biome_settings_are_written_only_where_none_exist(
    tmp_path: Path,
    existing: str,
) -> None:
    if existing:
        (tmp_path / existing).write_text("{}\n")
    install._write_biome(tmp_path)
    written = tmp_path / "biome.json"
    if existing:
        assert sorted(path.name for path in tmp_path.iterdir()) == [existing]
        assert (tmp_path / existing).read_text() == "{}\n"
    else:
        settings = json_loads(written.read_text(), dict[str, object])
        assert from_plain(settings["formatter"], dict[str, object]) == {
            "indentStyle": "space",
            "indentWidth": 2,
            "lineWidth": 88,
        }


@pytest.mark.parametrize(
    ("existing", "text", "kept"),
    [
        ("", "", False),
        ("typos.toml", "[default]\n", True),
        ("_typos.toml", "[default]\n", True),
        (".typos.toml", "[default]\n", True),
        ("pyproject.toml", "[tool.typos.default]\n", True),
        ("pyproject.toml", "[tool.ruff]\n", False),
    ],
)
def test_typos_settings_are_written_only_where_none_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    existing: str,
    text: str,
    kept: bool,
) -> None:
    """Typos reads one settings file, so ours must never shadow a project's own."""
    module = tmp_path / "wheel" / "install.py"
    module.parent.mkdir()
    module.with_name("install_typos.toml").write_text("[files]\n")
    monkeypatch.setattr(install, "_THIS", module)
    project = tmp_path / "project"
    project.mkdir()
    if existing:
        (project / existing).write_text(text)
    install._write_typos(project)
    if kept:
        assert sorted(path.name for path in project.iterdir()) == [existing]
        assert (project / existing).read_text() == text
    else:
        assert (project / "_typos.toml").read_text() == "[files]\n"


def test_hook_config_moves_a_codespell_hook_to_typos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    typos: dict[str, object] = {
        "id": "typos",
        "name": "typos",
        "entry": "uv run typos",
        "args": ["--force-exclude"],
    }
    monkeypatch.setattr(
        install,
        "_hook_repos",
        lambda: [{"repo": "local", "hooks": [typos]}],
    )
    original = (
        "repos:\n- repo: local\n  hooks:\n  - id: codespell\n    name: codespell\n"
        "    entry: uv run codespell\n    args: [-w]\n    exclude: ^vendor/\n"
    )
    configured = install.hook_config(original)
    assert yaml.safe_load(configured) == {
        "repos": [{"repo": "local", "hooks": [{**typos, "exclude": "^vendor/"}]}],
    }
    assert install.hook_config(configured) == configured


def test_a_project_hook_named_codespell_that_runs_something_else_is_kept() -> None:
    expected: list[dict[str, object]] = [{"hooks": [{"entry": "uv run typos"}]}]
    original = "hooks:\n- {id: codespell, entry: ./bin/spell}\n"
    assert install._upgrade_hooks(original, expected=expected) == original


def test_project_config_drops_codespell_from_the_pre_commit_group() -> None:
    text = install.project_config(
        '[dependency-groups]\npre-commit = ["codespell>=2.4.3", "codespellx", '
        '"codespell[toml]", "ruff"]\n',
        name="demo",
    )
    assert tomllib.loads(text)["dependency-groups"]["pre-commit"] == [
        "codespellx",
        "ruff",
    ]


def test_invalid_config_prevents_partial_setup(tmp_path: Path) -> None:
    path = tmp_path / ".pre-commit-config.yaml"
    path.write_text("repos: broken\n")
    with pytest.raises(ValueError, match=r"repos|list"):
        install.install(tmp_path)
    assert not (tmp_path / "pyproject.toml").exists()
    assert path.read_text() == "repos: broken\n"


def test_install_propagates_dependency_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(
        argv: Sequence[str],
        *,
        cwd: Path,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        assert cwd == tmp_path
        assert check
        raise subprocess.CalledProcessError(7, argv)

    monkeypatch.setattr(subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError) as caught:
        install.install(tmp_path)
    assert caught.value.returncode == 7


@pytest.mark.parametrize("text", ["tool = 4\n", '[tool]\nuv = "broken"\n'])
def test_project_config_rejects_invalid_tables(text: str) -> None:
    with pytest.raises(TypeError, match="TOML table"):
        install.project_config(text, name="demo")


def test_packaged_hook_template_is_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = tmp_path / "install.py"
    module.with_name("install_hooks.yaml").write_text(
        "repos:\n- repo: https://example.test/hooks\n  rev: v1\n"
        "  hooks:\n  - id: custom\n    stages: [pre-commit]\n",
    )
    monkeypatch.setattr(install, "_THIS", module)
    text = install.hook_config("")
    assert "repo: https://example.test/hooks" in text
    assert "rev: v1" in text
    assert "id: custom" in text
    assert install.hook_config(text) == text


def test_project_name_without_letters_is_valid() -> None:
    text = install.project_config("", name="...")
    assert tomllib.loads(text)["project"]["name"] == "project"


def test_packaged_defaults_preserve_test_semantics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = tmp_path / "install.py"
    module.with_name("install_defaults.toml").write_text(
        '[tool.codedoctor.lint]\nexclude = ["*_test.py **/tests/test*.py = assert globals", '
        '"conftest.py = module-side-effects", "private.py = globals"]\n',
    )
    monkeypatch.setattr(policy, "_THIS", module)
    configured = tomllib.loads(install.project_config("", name="demo"))
    assert configured["tool"]["codedoctor"]["lint"] == {
        "select": "ALL",
        "fix": "ALL",
        "set": [
            "import-alias.first-party=demo",
            "test-footer.runner=codedoctor.lib.testing.runner",
            "userdirs-namespace.namespace=demo",
        ],
        "exclude": [
            "*_test.py test_*.py **/tests/test*.py = assert globals",
            "conftest.py = module-side-effects",
        ],
    }


def test_a_checkout_without_the_packaged_defaults_reads_its_nearest_pyproject(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the wheel carries ``install_defaults.toml``; a source tree has none."""
    (tmp_path / "pyproject.toml").write_text(
        '[tool.codedoctor.lint]\nexclude = ["conftest.py = module-side-effects"]\n',
    )
    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    # A test pattern named only after the ``=`` is a rule's argument, not its files.
    (tmp_path / "pkg" / "pyproject.toml").write_text(
        "[tool.codedoctor.lint]\nexclude = ["
        '"*_test.py = assert", "**/tests/test*.py = globals", '
        '"private.py = conftest.py = globals"]\n',
    )
    monkeypatch.setattr(policy, "_THIS", tmp_path / "pkg" / "sub" / "install.py")

    configured = tomllib.loads(install.project_config("", name="demo"))

    assert configured["tool"]["codedoctor"]["lint"]["exclude"] == [
        "*_test.py test_*.py = assert",
        "**/tests/test*.py = globals",
    ]


@pytest.mark.parametrize("supported", [">=3.10", "==3.14.*", "~=3.13", "<4"])
def test_checker_versions_follow_the_project_floor(supported: str) -> None:
    text = install.project_config(
        f'[project]\nname = "my-project"\nrequires-python = "{supported}"\n',
        name="directory",
    )
    config = tomllib.loads(text)
    version = {">=3.10": "3.10", "==3.14.*": "3.14", "~=3.13": "3.13", "<4": "3.12"}[
        supported
    ]
    assert config["tool"]["ruff"]["target-version"] == "py" + version.replace(".", "")
    assert config["tool"]["ruff"]["lint"]["isort"]["known-first-party"] == [
        "my_project",
    ]
    assert config["tool"]["ty"]["environment"]["python-version"] == version
    assert config["tool"]["pyrefly"]["python-version"] == version + ".0"
    assert config["tool"]["basedpyright"]["pythonVersion"] == version
    assert (
        config["tool"]["codedoctor"]["lint"]["set"][0]
        == "import-alias.first-party=my_project"
    )
    assert install.project_config(text, name="different-directory") == text


def test_check_detects_new_and_stale_configuration(tmp_path: Path) -> None:
    assert not install.current(tmp_path)
    path = tmp_path / "pyproject.toml"
    path.write_text(install.project_config("", name=tmp_path.name))
    assert install.current(tmp_path)
    document = tomlkit.parse(path.read_text())
    document["tool"]["ruff"]["show-fixes"] = False
    path.write_text(tomlkit.dumps(document))
    assert install.current(tmp_path)
    path.write_text('[project]\nname = "demo"\n')
    assert not install.current(tmp_path)


if __name__ == "__main__":
    from codedoctor.lib.testing.runner import test_main

    test_main(__file__)
