"""Every script and module must at least compile: a syntax error in a launcher
otherwise only shows up after the unit tests on Kaggle (Phase 2 Task 3, v1)."""
import py_compile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "scripts").rglob("*.py")) + sorted((ROOT / "src").rglob("*.py"))


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_compiles(path):
    py_compile.compile(str(path), doraise=True, cfile=None)
