"""AST-based architecture boundary checks (Rule 4 & Rule 5)."""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "primordial_void"
FORBIDDEN_IN_CORE = ("primordial_void.adapters", "minecraft", "mineflayer", "paper")


def _imports_in_file(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    found: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_core_imports_no_adapters_or_minecraft() -> None:
    core_dir = PACKAGE_ROOT / "core"
    for py_file in sorted(core_dir.rglob("*.py")):
        for mod in _imports_in_file(py_file):
            for forbidden in FORBIDDEN_IN_CORE:
                assert forbidden not in mod, f"{py_file} illegally imports {mod}"


def test_visualization_imports_no_adapters_or_minecraft() -> None:
    viz_dir = PACKAGE_ROOT / "visualization"
    for py_file in sorted(viz_dir.rglob("*.py")):
        for mod in _imports_in_file(py_file):
            for forbidden in FORBIDDEN_IN_CORE:
                assert forbidden not in mod, f"{py_file} illegally imports {mod}"


def test_oracles_never_import_visualization() -> None:
    ver_dir = PACKAGE_ROOT / "verification"
    for py_file in sorted(ver_dir.rglob("*.py")):
        for mod in _imports_in_file(py_file):
            assert "visualization" not in mod, (
                f"{py_file} illegally reads overlay/viz module {mod}"
            )
