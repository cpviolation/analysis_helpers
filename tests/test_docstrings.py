"""Guard the docstring conventions: Google style, no reST ``:param`` fields."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "analysis_helpers"
MODULES = sorted(p for p in SRC.glob("*.py") if p.name != "__init__.py")
# fully documented modules: every public function/class/method needs a docstring
COMPLETE = ("dalitz.py", "phasespace.py", "selection_metrics.py")


def _definitions(path):
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            yield node


@pytest.mark.parametrize("path", MODULES, ids=lambda p: p.name)
def test_no_rest_param_fields(path):
    for node in _definitions(path):
        doc = ast.get_docstring(node) or ""
        assert ":param " not in doc and ":returns:" not in doc, f"{path.name}:{node.name} uses reST fields"


@pytest.mark.parametrize("name", COMPLETE)
def test_public_definitions_are_documented(name):
    for node in _definitions(SRC / name):
        if node.name.startswith("_") and node.name != "__init__":
            continue
        assert ast.get_docstring(node), f"{name}:{node.name} has no docstring"
