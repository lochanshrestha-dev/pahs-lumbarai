"""Task 8: QC log summary on a hand-made log."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import qc_summary as Q  # noqa: E402

LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]
STACKS = ["sag_t2_mid", "sag_t1_left", "sag_t1_right", "ax_t2"]


def make_log(path, reviewed=True):
    rows = []
    k = 0
    for s in (1, 2, 3, 4):
        for src in ("nnunet", "coords"):
            k += 1
            for lv in LEVELS:
                for st in STACKS:
                    status = "OK"
                    if src == "nnunet" and s == 1 and lv == "l5_s1" and st == "ax_t2":
                        status = "wrong level"
                    if src == "nnunet" and s == 2 and lv == "l1_l2" and st == "sag_t1_left":
                        status = "target not in crop"
                    if s == 3 and lv == "l1_l2" and st == "ax_t2":
                        status = "missing: no axial coverage"
                    rows.append(dict(screen_id=f"Q{k:03d}", study_id=s, source=src, level=lv, stack=st,
                                     status=status, note="x, \"y\"" if status != "OK" else "",
                                     reviewed=reviewed or k > 1, reviewed_at=""))
    pd.DataFrame(rows).to_csv(path, index=False)


def test_wilson():
    p, lo, hi = Q.wilson(0, 20)
    assert p == 0 and lo == 0 and 0.15 < hi < 0.17
    p, lo, hi = Q.wilson(10, 20)
    assert lo < 0.5 < hi and lo == pytest.approx(1 - hi)


def test_summary(tmp_path):
    make_log(tmp_path / "qc_log.csv")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/qc_summary.py"), "--log",
                        str(tmp_path / "qc_log.csv")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    rates = pd.read_csv(tmp_path / "qc_rates.csv")
    o = rates[rates["stack"].isna() & rates.level.isna()].set_index(["source", "unit"])
    # 4 studies x 20 stacks, minus 1 missing each -> 79 reviewed per pathway
    assert o.loc[("nnunet", "stack")].n == 79 and o.loc[("nnunet", "stack")].failed == 2
    assert o.loc[("coords", "stack")].failed == 0
    assert o.loc[("nnunet", "bundle")].n == 20 and o.loc[("nnunet", "bundle")].failed == 2
    f = pd.read_csv(tmp_path / "qc_failures.csv")
    assert sorted(f.status) == ["target not in crop", "wrong level"] and (f.source == "nnunet").all()
    s = json.loads((tmp_path / "qc_summary.json").read_text())
    assert s["complete"] and s["diff_stack"]["diff"] == pytest.approx(2 / 79)
    assert s["diff_stack"]["ci_low"] <= s["diff_stack"]["diff"] <= s["diff_stack"]["ci_high"]


def test_incomplete_log_fails(tmp_path):
    make_log(tmp_path / "qc_log.csv", reviewed=False)
    r = subprocess.run([sys.executable, str(ROOT / "scripts/qc_summary.py"), "--log",
                        str(tmp_path / "qc_log.csv")], capture_output=True, text=True)
    assert r.returncode == 1 and "7 / 8" in r.stdout
