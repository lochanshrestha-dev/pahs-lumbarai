#!/usr/bin/env python3
"""Task 8 (CPU): the PI's manual QC page for the Task 7 bundles.

    python scripts/make_qc_pages.py --config configs/phase1.yaml

Inputs: LumbarDISC and the Task 7 run (out_dir/level_stacks_m<margin>, or the
kaggle-phase1-task7 output attached).

Cases (PI, 9 Dec 2026): ``qc.n_studies`` random validation studies, excluding the
Task 7 review studies, each shown once per pathway (nnU-Net and RSNA-coordinate
reference): one screen per study x pathway, all five levels, the four stacks of
each level. Screens are in a fixed random order and the pathway is not shown
(blinded). Each stack: OK or a failure type (qc_page.FAILURE_TYPES).

Outputs in out_dir/qc_m<margin>/:
  qc.html            open locally in a browser; "Save log" writes qc_log.csv
  img/               5-slice strips (centre slice shown, all 5 on demand) and scouts
  qc_cases.csv       the screens: screen id, study, pathway
  run_info.json

Checks:
  * cases from the validation partition only, none from the Task 7 review
  * every screen has all 5 x 4 cells, each an image or a typed "missing"
  * both pathways shown for every study
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from pahs_lumbarai import paths, slices as T  # noqa: E402
from pahs_lumbarai.config import load_config, log_run  # noqa: E402
from pahs_lumbarai.constants import LEVELS  # noqa: E402
from pahs_lumbarai.qc import scout_sheet  # noqa: E402
from pahs_lumbarai.qc_page import write_page  # noqa: E402
from pahs_lumbarai.split import load_manifest, studies  # noqa: E402


def find_task7(cfg, margin: int) -> Path:
    local = Path(cfg["paths"]["out_dir"]) / f"level_stacks_m{margin}"
    if (local / "stack_manifest.csv").is_file():
        return local
    from pahs_lumbarai.nnunet import run
    hits = [h for h in run.find_all(Path(cfg["nnunet"].get("inputs_dir", "/kaggle/input")),
                                    f"level_stacks_m{margin}") if (h / "stack_manifest.csv").is_file()]
    if not hits:
        sys.exit("Task 7 run not found: attach the kaggle-phase1-task7 output")
    return hits[0]


def save_strip(arr: np.ndarray, path: Path):
    from PIL import Image
    Image.fromarray(np.hstack(list(arr)).astype(np.uint8)).save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase1.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    qc = cfg["qc"]
    margin = float(cfg["crops"]["chosen_margin_mm"])
    root = paths.find_lumbardisc(cfg["paths"].get("lumbardisc"))
    if root is None:
        sys.exit("LumbarDISC not found")
    images_root = root / "train_images"
    manifest_path = ROOT / cfg["split"]["manifest"]
    split = load_manifest(manifest_path)
    val = set(studies(split, "val"))

    t7 = find_task7(cfg, int(margin))
    print(f"Task 7 run: {t7}")
    man = pd.read_csv(t7 / "stack_manifest.csv", low_memory=False)
    import json
    info7 = json.loads((t7 / "run_info.json").read_text()) if (t7 / "run_info.json").is_file() else {}
    excluded = set(info7.get("review_studies", []))
    pool = sorted((val & set(man.study_id)) - excluded)
    rng = np.random.default_rng(int(qc.get("seed", 42)))
    n = min(int(qc["n_studies"]), len(pool))
    cases = sorted(rng.choice(pool, n, replace=False).tolist())
    screens = [(s, src) for s in cases for src in T.SOURCES]
    order = rng.permutation(len(screens))
    screens = [screens[k] for k in order]
    print(f"QC: {n} validation studies x {len(T.SOURCES)} pathways = {len(screens)} screens "
          f"(excluded {len(excluded)} Task 7 review studies)")

    out = Path(cfg["paths"]["out_dir"]) / f"qc_m{int(margin)}"
    img = out / "img"
    img.mkdir(parents=True, exist_ok=True)
    npz = {}
    page, rows, errors = [], [], []
    for k, (s, src) in enumerate(screens, 1):
        sid = f"Q{k:03d}"
        m = man[(man.study_id == s) & (man.source == src)]
        if s not in npz:
            f = t7 / "stacks" / f"{int(s)}.npz"
            npz[s] = dict(np.load(f)) if f.is_file() else {}
        cells = {}
        for lv in LEVELS:
            cells[lv] = {}
            for st in T.STACKS:
                r = m[(m.level == lv) & (m["stack"] == st)]
                key = T.stack_key(lv, st, src)
                if r.empty or r.iloc[0].status != "ok" or key not in npz[s]:
                    why = r.iloc[0].status if len(r) else "no row"
                    cells[lv][st] = {"missing": why if why != "ok" else "no pixels"}
                    continue
                name = f"{sid}_{lv}_{st}.png"
                save_strip(npz[s][key], img / name)
                cells[lv][st] = {"img": f"img/{name}"}
        scout = None
        try:
            pnl = T.scout_panel(images_root, m, margin)
            if pnl:
                pnl["label"] = f"{sid}: midline sag T2, axial centre slices"
                scout_sheet([pnl], img / f"{sid}_scout.png", "", ncols=1, cell_in=4.4)
                scout = f"img/{sid}_scout.png"
        except Exception as e:  # noqa: BLE001
            errors.append(f"{sid} scout: {type(e).__name__}: {e}")
        page.append(dict(id=sid, study=int(s), src=src, scout=scout, cells=cells))
        rows.append(dict(screen_id=sid, study_id=int(s), source=src, scout=scout is not None))
    run_id = f"qc_m{int(margin)}_{int(qc.get('seed', 42))}_{n}"
    write_page(out / "qc.html", page, LEVELS, T.STACKS, run_id)
    cs = pd.DataFrame(rows, columns=["screen_id", "study_id", "source", "scout"])
    cs.to_csv(out / "qc_cases.csv", index=False)

    checks = []
    checks.append((f"{int(qc['n_studies'])} cases from validation only, none from the Task 7 review",
                   0 < n == int(qc["n_studies"]) and set(cases) <= val and not set(cases) & excluded,
                   f"{n} studies"))
    complete = all(len(p["cells"][lv]) == len(T.STACKS) and
                   all(("img" in c) or ("missing" in c) for c in p["cells"][lv].values())
                   for p in page for lv in LEVELS)
    n_img = sum("img" in c for p in page for lv in LEVELS for c in p["cells"][lv].values())
    n_miss = sum("missing" in c for p in page for lv in LEVELS for c in p["cells"][lv].values())
    checks.append(("Every screen has all 5 x 4 cells (image or typed missing)", complete,
                   f"{n_img} images, {n_miss} missing"))
    both = len(cs) > 0 and cs.groupby("study_id").source.nunique().eq(len(T.SOURCES)).all()
    checks.append(("Both pathways shown for every study", bool(both), f"{len(cs)} screens"))
    for e in errors:
        print("  " + e)
    print("\n" + "=" * 70 + "\nTASK 8 QC PAGE\n" + "=" * 70)
    for name, ok, det in checks:
        print(f"  [{'PASS' if ok else 'MISMATCH'}] {name}  ({det})")
    log_run(out, cfg, seed=cfg.get("seed"), manifest_path=manifest_path,
            extra={"task7_dir": str(t7), "cases": cases, "n_screens": len(page), "scout_errors": errors,
                   "checks": [dict(name=a, passed=bool(b), detail=c) for a, b, c in checks]})
    print(f"\nOpen {out / 'qc.html'} in a browser (keep the img/ folder next to it).")
    sys.exit(0 if all(ok for _, ok, _ in checks) else 1)


if __name__ == "__main__":
    main()
