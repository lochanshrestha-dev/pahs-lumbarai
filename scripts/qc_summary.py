#!/usr/bin/env python3
"""Task 8: summary of the PI's QC log (D6).

    python scripts/qc_summary.py --log outputs/task8/qc_log.csv [--out outputs/task8]

Reads the CSV saved from qc.html (one row per screen x level x stack). A stack is
"reviewed" unless its status starts with "missing"; it failed if its status is
not "OK". A bundle (study x level) failed if any of its reviewed stacks failed.

Reports, per pathway (nnunet = localizer, coords = RSNA reference):
  * stack and bundle failure rates with Wilson 95% intervals
  * by stack, by level, and by failure type
  * missing stacks by reason
  * nnU-Net minus reference failure rate, study-level paired bootstrap 95% CI
    (2,000 resamples, seed 42)
  * the list of failures with the PI's notes

Check: every screen marked reviewed (QC complete). Writes qc_summary.json,
qc_rates.csv and qc_failures.csv next to the log (or to --out).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

N_BOOT, SEED = 2000, 42


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (np.nan, np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def load_log(path) -> pd.DataFrame:
    log = pd.read_csv(path, keep_default_na=False)
    need = {"screen_id", "study_id", "source", "level", "stack", "status", "reviewed"}
    if not need <= set(log.columns):
        sys.exit(f"not a QC log: missing columns {need - set(log.columns)}")
    log["reviewed"] = log.reviewed.astype(str).str.lower() == "true"
    log["missing"] = log.status.str.startswith("missing")
    log["failed"] = ~log.missing & (log.status != "OK")
    return log


def rate_rows(df: pd.DataFrame, by: list, unit: str) -> list:
    rows = []
    for keys, g in df.groupby(by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        k, n = int(g.failed.sum()), len(g)
        p, lo, hi = wilson(k, n)
        rows.append(dict(zip(by, keys), unit=unit, n=n, failed=k, rate=p, ci_low=lo, ci_high=hi))
    return rows


def paired_diff(df: pd.DataFrame, rng) -> dict:
    """nnunet minus coords failure rate, resampling studies."""
    per = df.groupby(["study_id", "source"]).failed.agg(["sum", "size"]).unstack("source")
    per = per.dropna()
    if per.empty or "nnunet" not in per["sum"] or "coords" not in per["sum"]:
        return {}
    k1, n1 = per["sum"]["nnunet"].values, per["size"]["nnunet"].values
    k0, n0 = per["sum"]["coords"].values, per["size"]["coords"].values
    point = k1.sum() / n1.sum() - k0.sum() / n0.sum()
    idx = rng.integers(0, len(per), (N_BOOT, len(per)))
    boot = k1[idx].sum(1) / n1[idx].sum(1) - k0[idx].sum(1) / n0[idx].sum(1)
    return dict(diff=float(point), ci_low=float(np.quantile(boot, 0.025)),
                ci_high=float(np.quantile(boot, 0.975)), n_studies=int(len(per)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    log = load_log(args.log)
    out = Path(args.out) if args.out else Path(args.log).parent
    out.mkdir(parents=True, exist_ok=True)

    screens = log.groupby("screen_id").reviewed.first()
    stacks = log[~log.missing]
    bundles = (stacks.groupby(["screen_id", "study_id", "source", "level"]).failed.any()
               .reset_index())
    rates = (rate_rows(stacks, ["source"], "stack") + rate_rows(bundles, ["source"], "bundle")
             + rate_rows(stacks, ["source", "stack"], "stack") + rate_rows(stacks, ["source", "level"], "stack")
             + rate_rows(bundles, ["source", "level"], "bundle"))
    rates = pd.DataFrame(rates)
    for c in ("stack", "level"):
        if c not in rates:
            rates[c] = np.nan
    overall = rates[rates["stack"].isna() & rates.level.isna()]
    rates.to_csv(out / "qc_rates.csv", index=False)
    fails = stacks[stacks.failed][["screen_id", "study_id", "source", "level", "stack", "status", "note"]]
    fails.to_csv(out / "qc_failures.csv", index=False)
    rng = np.random.default_rng(SEED)
    diff_stack = paired_diff(stacks, rng)
    diff_bundle = paired_diff(bundles, np.random.default_rng(SEED))
    types = stacks[stacks.failed].groupby(["source", "status"]).size().unstack(fill_value=0)
    missing = log[log.missing].groupby(["source", "status"]).size().unstack(fill_value=0)

    pd.set_option("display.width", 200)
    fmt = lambda r: f"{100 * r.rate:.1f}% ({100 * r.ci_low:.1f}-{100 * r.ci_high:.1f}), {r.failed}/{r.n}"  # noqa: E731
    print(f"Screens: {len(screens)}, reviewed {int(screens.sum())}; studies {log.study_id.nunique()}")
    for unit in ("stack", "bundle"):
        print(f"\n{unit.capitalize()} failure rate by pathway:")
        for r in overall[overall.unit == unit].itertuples():
            print(f"  {r.source:7s} {fmt(r)}")
    if rates["stack"].notna().any():
        print("\nStack failure rate by stack (%):")
        t = rates[(rates.unit == "stack") & rates["stack"].notna()]
        print((t.pivot(index="stack", columns="source", values="rate") * 100).round(1).to_string())
    if rates.level.notna().any():
        print("\nBundle failure rate by level (%):")
        t = rates[(rates.unit == "bundle") & rates.level.notna()]
        print((t.pivot(index="level", columns="source", values="rate") * 100).round(1).to_string())
    print("\nFailures by type:")
    print(types.to_string() if len(types) else "  none")
    print("\nMissing stacks by reason:")
    print(missing.to_string() if len(missing) else "  none")
    for name, d in (("stack", diff_stack), ("bundle", diff_bundle)):
        if d:
            print(f"\nnnU-Net minus reference, {name} failure rate: {100 * d['diff']:+.1f} points "
                  f"(95% CI {100 * d['ci_low']:+.1f} to {100 * d['ci_high']:+.1f}; {d['n_studies']} studies, "
                  f"paired bootstrap)")
    complete = bool(screens.all())
    print("\n" + "=" * 70 + "\nTASK 8 QC LOG\n" + "=" * 70)
    print(f"  [{'PASS' if complete else 'MISMATCH'}] Every screen reviewed  "
          f"({int(screens.sum())} / {len(screens)})")
    summary = dict(log=str(args.log), screens=int(len(screens)), reviewed=int(screens.sum()),
                   complete=complete, diff_stack=diff_stack, diff_bundle=diff_bundle,
                   failures_by_type=types.to_dict() if len(types) else {},
                   missing_by_reason=missing.to_dict() if len(missing) else {})
    (out / "qc_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    main()
