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


def test_launcher_deals_runs_to_gpus_in_turn():
    import importlib.util
    spec = importlib.util.spec_from_file_location("launcher", ROOT / "scripts/run_stage2_parallel.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    runs = ["dwce:42", "dwce:43", "dwce:44", "ce_ord:42", "ce_ord:43", "ce_ord:44"]
    q = m.queues(runs, 2)
    assert q == [["dwce:42", "dwce:44", "ce_ord:43"], ["dwce:43", "ce_ord:42", "ce_ord:44"]]
    assert sorted(sum(q, [])) == sorted(runs)
    assert m.queues(runs[:1], 2) == [["dwce:42"], []]
    assert m.run_name("coral:43", "coords", True) == "smoke_coords_coral_s43"
