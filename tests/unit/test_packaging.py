"""Packaging: the metadata in pyproject.toml matches the code, and the
README PyPI shows (scripts/pypi_readme.py) has working links.

Packages are found, not listed, but the include pattern can still drift
from the tree in either direction: a package left out of the wheel, or
something that isn't Allie swept in. And the runtime dependencies are
what `allie` imports, no more. Building and installing the wheel is
tested by the release workflow, in a clean virtual environment.
"""

from __future__ import annotations

import ast
import fnmatch
import importlib.metadata
import importlib.util
import re
import tomllib
from pathlib import Path
from types import ModuleType

import allie

_ROOT = Path(__file__).resolve().parents[2]
_PROJECT = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _packages_on_disk() -> set[str]:
    return {
        ".".join(init.parent.relative_to(_ROOT).parts)
        for init in (_ROOT / "allie").rglob("__init__.py")
    }


def _packages_found(include: list[str]) -> set[str]:
    """What setuptools' package discovery finds with `namespaces = false`:
    directories with an __init__.py, under packages all the way up from
    the root, whose dotted names match an `include` pattern."""
    found: set[str] = set()
    for init in _ROOT.rglob("__init__.py"):
        parts = init.parent.relative_to(_ROOT).parts
        if not parts or any(
            not (_ROOT.joinpath(*parts[:depth]) / "__init__.py").exists()
            for depth in range(1, len(parts))
        ):
            continue
        name = ".".join(parts)
        if any(fnmatch.fnmatchcase(name, pattern) for pattern in include):
            found.add(name)
    return found


def _imported_top_level_modules() -> set[str]:
    modules: set[str] = set()
    for path in (_ROOT / "allie").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                modules.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules.add(node.module.split(".")[0])
    return modules


def test_the_found_packages_are_exactly_the_packages_in_the_tree() -> None:
    find = _PROJECT["tool"]["setuptools"]["packages"]["find"]
    assert find["namespaces"] is False
    assert _packages_found(find["include"]) == _packages_on_disk()
    assert len(_packages_on_disk()) >= 15


def test_runtime_dependencies_are_what_allie_imports() -> None:
    declared = {
        requirement.split(">")[0].split("=")[0].split("<")[0].strip()
        for requirement in _PROJECT["project"]["dependencies"]
    }
    third_party = {"numpy", "llvmlite", "pandas"}  # every one the project has ever used
    assert declared == _imported_top_level_modules() & third_party


def test_the_version_is_the_same_everywhere() -> None:
    # Written once, in allie/__init__.py; pyproject.toml reads it from there...
    assert "version" not in _PROJECT["project"]
    assert _PROJECT["tool"]["setuptools"]["dynamic"]["version"] == {"attr": "allie.__version__"}
    # ...and the installed package's metadata says the same.
    assert importlib.metadata.version("allie-lang") == allie.__version__


def _pypi_readme() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "pypi_readme", _ROOT / "scripts" / "pypi_readme.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_distribution_is_allie_lang_and_the_command_is_allie() -> None:
    project = _PROJECT["project"]
    assert project["name"] == "allie-lang"
    assert project["scripts"] == {"allie": "allie.cli:main"}
    assert project["dynamic"] == ["version"]  # from allie.__version__, nowhere else
    assert re.fullmatch(r"\d+\.\d+\.\d+", allie.__version__)


def test_the_changelog_has_a_section_for_this_version() -> None:
    changelog = (_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{allie.__version__}]" in changelog
    assert f"[{allie.__version__}]: https://github.com/WoolyBro/Allie/" in changelog


def test_links_are_pinned_to_the_release_and_images_served_raw() -> None:
    module = _pypi_readme()
    text = (
        "See [the case study](docs/case-study.md), [here](./LICENSE) and "
        "[uv](https://docs.astral.sh/uv/) or [below](#install).\n"
        "![demo](docs/media/cheat_demo.svg)"
    )
    assert module.absolute(text, "v0.2.0") == (
        "See [the case study](https://github.com/WoolyBro/Allie/blob/v0.2.0/docs/case-study.md), "
        "[here](https://github.com/WoolyBro/Allie/blob/v0.2.0/LICENSE) and "
        "[uv](https://docs.astral.sh/uv/) or [below](#install).\n"
        "![demo](https://raw.githubusercontent.com/WoolyBro/Allie/v0.2.0/docs/media/cheat_demo.svg)"
    )


def test_every_relative_link_in_the_readme_names_a_real_file() -> None:
    module = _pypi_readme()
    readme = (_ROOT / "README.md").read_text(encoding="utf-8")
    targets = module.relative_targets(readme)
    assert len(targets) >= 10
    missing = [target for target in targets if not (_ROOT / target).exists()]
    assert missing == []
    # And after rewriting, none is left relative.
    assert module.relative_targets(module.absolute(readme, "v0.2.0")) == []
