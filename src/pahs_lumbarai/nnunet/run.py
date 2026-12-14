"""Glue for running nnU-Net v2 on Kaggle: folders, trainer install, resume.

nnU-Net reads three folders from environment variables. Here they live under
one work root:

    <work>/nnUNet_raw/Dataset501_SPIDER/      imagesTr, labelsTr, imagesTs, labelsTs
    <work>/nnUNet_preprocessed/Dataset501_SPIDER/
    <work>/nnUNet_results/Dataset501_SPIDER/<trainer>__nnUNetPlans__3d_fullres/fold_0/

Nothing here imports nnunetv2 at module level, so the package imports (and
the smoke test passes) without it installed.
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path

TRAINER_FILE = Path(__file__).with_name("nnUNetTrainer_PAHS.py")
EXIT_PAUSED = 75


def dataset_name(dataset_id: int, short: str = "SPIDER") -> str:
    return f"Dataset{int(dataset_id):03d}_{short}"


def set_env(work: Path) -> dict:
    work = Path(work)
    env = {"nnUNet_raw": str(work / "nnUNet_raw"),
           "nnUNet_preprocessed": str(work / "nnUNet_preprocessed"),
           "nnUNet_results": str(work / "nnUNet_results")}
    for k, v in env.items():
        Path(v).mkdir(parents=True, exist_ok=True)
        os.environ[k] = v
    return env


def install_trainer() -> Path:
    """Copy nnUNetTrainer_PAHS.py into the installed nnunetv2 trainer folder, where
    nnUNetv2_train and the predictor look trainers up by class name."""
    import nnunetv2
    dest = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / TRAINER_FILE.name
    shutil.copyfile(TRAINER_FILE, dest)
    return dest


def model_dir(results: Path, dataset: str, trainer: str, configuration: str = "3d_fullres",
              plans: str = "nnUNetPlans") -> Path:
    return Path(results) / dataset / f"{trainer}__{plans}__{configuration}"


def fold_state(fold_dir: Path) -> str:
    """'final' (training finished), 'latest' (paused), 'best' only, or 'none'."""
    for name in ("final", "latest", "best"):
        if (Path(fold_dir) / f"checkpoint_{name}.pth").is_file():
            return name
    return "none"


def find_previous_results(search_root: Path, dataset: str, trainer: str,
                          configuration: str = "3d_fullres") -> Path | None:
    """A model folder from an earlier session attached as a Kaggle input, if any.
    Prefers one with a finished fold, then the furthest-trained one."""
    root = Path(search_root)
    if not root.is_dir():
        return None
    hits = find_all(root, f"nnUNet_results/{dataset}/{trainer}__nnUNetPlans__{configuration}")
    if not hits:
        return None
    rank = {"final": 3, "latest": 2, "best": 1, "none": 0}

    def score(p: Path):
        folds = [f for f in p.glob("fold_*") if f.is_dir()]
        return max((rank[fold_state(f)] for f in folds), default=0), \
            max((f.stat().st_mtime for f in folds), default=0)
    return max(hits, key=score)


def find_input(search_root: Path, rel: str, max_depth: int = 6) -> Path | None:
    """First folder ending in ``rel`` (e.g. 'nnUNet_preprocessed/Dataset501_SPIDER')
    under a Kaggle input root, searched by depth so big DICOM inputs aren't walked."""
    root = Path(search_root)
    if not root.is_dir():
        return None
    for d in range(0, max_depth + 1):
        hits = sorted(p for p in root.glob("*/" * d + rel) if p.is_dir())
        if hits:
            return hits[0]
    return None


def link_tree(src: Path, dst: Path) -> int:
    """Mirror src into dst with real folders and symlinked files, so nnU-Net can
    add files next to read-only Kaggle inputs. Returns the number of files linked."""
    src, dst = Path(src), Path(dst)
    n = 0
    for p in src.rglob("*"):
        q = dst / p.relative_to(src)
        if p.is_dir():
            q.mkdir(parents=True, exist_ok=True)
        elif not q.exists():
            q.parent.mkdir(parents=True, exist_ok=True)
            q.symlink_to(p)
            n += 1
    return n


def predict_with_fallback(predict, cases: list, in_path, out_stem, done) -> dict:
    """Run predict(inputs, outputs, n_proc) on a chunk of cases; if the chunk fails,
    predict its cases one at a time so one bad series cannot stop the run.

    predict: callable(list of [input file], list of output stem, n_proc) -> None.
    in_path(case) / out_stem(case): file names; done(case): True once its output exists.
    Returns {case: "error: nnU-Net: ..."} for every case that still failed (added 14 Dec
    2026: a degenerate test series crashed nnU-Net's preprocessing worker).
    """
    errors = {}
    try:
        predict([[str(in_path(c))] for c in cases], [str(out_stem(c)) for c in cases], 2)
        return errors
    except Exception as e:  # noqa: BLE001
        print(f"  chunk failed ({type(e).__name__}: {e}); predicting its series one by one",
              flush=True)
    for c in cases:
        if done(c):
            continue
        try:
            predict([[str(in_path(c))]], [str(out_stem(c))], 1)
        except Exception as e:  # noqa: BLE001
            errors[c] = f"error: nnU-Net: {type(e).__name__}: {str(e)[:200]}"
            print(f"  {c}: {errors[c]}", flush=True)
    return errors


SKIP_DIRS = {"train_images", "test_images"}     # RSNA DICOM trees: never walked


def find_all(search_root: Path, rel: str, max_depth: int = 7) -> list[Path]:
    """Every folder ending in ``rel`` under a Kaggle input root, at most max_depth
    folders below it. Does not descend into the competition's DICOM folders, so it
    stays fast when LumbarDISC is attached."""
    import os

    root = Path(search_root)
    if not root.is_dir():
        return []
    hits, frontier = [], [root]
    for _ in range(max_depth + 1):
        for d in frontier:
            if (d / rel).is_dir():
                hits.append(d / rel)
        nxt = []
        for d in frontier:
            try:
                with os.scandir(d) as it:
                    nxt += [Path(e.path) for e in it
                            if e.is_dir(follow_symlinks=False) and e.name not in SKIP_DIRS]
            except OSError:
                continue
        frontier = nxt
    return sorted(set(hits))
