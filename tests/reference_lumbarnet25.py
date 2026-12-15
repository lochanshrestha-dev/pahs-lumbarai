"""Verbatim copies of LumbarNet-25 functions (evaluate.py / train.py), used as
the reference the new code must match. Do not edit these to make tests pass.

Source: github.com/lochanshrestha-dev/lumbar-spine-grad-cam-classification
"""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, roc_auc_score

CONDITIONS = [
    'spinal_canal_stenosis',
    'left_neural_foraminal_narrowing',
    'right_neural_foraminal_narrowing',
    'left_subarticular_stenosis',
    'right_subarticular_stenosis',
]
LEVELS = ['l1_l2', 'l2_l3', 'l3_l4', 'l4_l5', 'l5_s1']
LABEL_COLS = [f'{c}_{l}' for c in CONDITIONS for l in LEVELS]
LABEL_MAP = {'Normal/Mild': 0, 'Moderate': 1, 'Severe': 2}


def make_patient_split(df, val_frac=0.15, test_frac=0.15, seed=42):
    unique_studies = df['study_id'].unique()
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_studies)
    n_total = len(shuffled)
    n_val = int(n_total * val_frac)
    n_test = int(n_total * test_frac)
    test_studies = set(shuffled[:n_test])
    val_studies = set(shuffled[n_test:n_test + n_val])
    train_studies = set(shuffled[n_test + n_val:])
    train_df = df[df['study_id'].isin(train_studies)].reset_index(drop=True)
    val_df = df[df['study_id'].isin(val_studies)].reset_index(drop=True)
    test_df = df[df['study_id'].isin(test_studies)].reset_index(drop=True)
    assert train_studies.isdisjoint(val_studies)
    assert train_studies.isdisjoint(test_studies)
    assert val_studies.isdisjoint(test_studies)
    return train_df, val_df, test_df


def compute_class_weights_np(df):
    all_labels = pd.to_numeric(df[LABEL_COLS].values.flatten(), errors='coerce')
    all_labels = all_labels[~np.isnan(all_labels)].astype(int)
    unique, counts = np.unique(all_labels, return_counts=True)
    total = counts.sum()
    class_counts = np.ones(3, dtype=np.float32)
    for u, c in zip(unique, counts):
        class_counts[u] = c
    return (total / (3 * class_counts)) ** 1.0


def per_output(g):
    y, p, ps = g.true_label.values, g.pred_label.values, g.prob_severe.values
    k = (cohen_kappa_score(y, p, labels=[0, 1, 2], weights='quadratic')
         if len(np.unique(y)) >= 2 else np.nan)
    ys, pp = (y == 2), (p == 2)
    auc = roc_auc_score(ys, ps) if 0 < ys.sum() < len(ys) else np.nan
    tp, fn = (ys & pp).sum(), (ys & ~pp).sum()
    fp, tn = (~ys & pp).sum(), (~ys & ~pp).sum()
    return dict(kappa=k, auc=auc,
                sens=tp / (tp + fn) if tp + fn else np.nan,
                spec=tn / (tn + fp) if tn + fp else np.nan,
                ppv=tp / (tp + fp) if tp + fp else np.nan,
                n_severe=int(ys.sum()), n=len(y))


def summarize(long_df):
    rows = {col: per_output(long_df[long_df.condition_level == col]) for col in LABEL_COLS}
    per = pd.DataFrame(rows).T.loc[LABEL_COLS]
    ys, pp = long_df.true_label.values == 2, long_df.pred_label.values == 2
    tp, fn = (ys & pp).sum(), (ys & ~pp).sum()
    fp, tn = (~ys & pp).sum(), (~ys & ~pp).sum()
    sens, spec, ppv = tp / (tp + fn), tn / (tn + fp), tp / (tp + fp)
    head = dict(macro_qwk=float(np.nanmean(per.kappa.astype(float))),
                n_qwk=int(per.kappa.notna().sum()),
                macro_auc=float(np.nanmean(per.auc.astype(float))),
                n_auc=int(per.auc.notna().sum()),
                sens=sens, spec=spec, ppv=ppv, f1=2 * ppv * sens / (ppv + sens),
                n_labels=len(long_df), n_severe=int(ys.sum()))
    return per, head


def bootstrap(long_df, n_macro, n_per, seed=42):
    rng = np.random.default_rng(seed)
    groups = {s: g for s, g in long_df.groupby('study_id')}
    studies = np.array(list(groups))
    macro = []
    for _ in range(n_macro):
        samp = pd.concat([groups[s] for s in rng.choice(studies, len(studies))])
        _, h = summarize(samp)
        macro.append([h['macro_qwk'], h['macro_auc'], h['sens'], h['spec'], h['ppv'], h['f1']])
    macro = np.array(macro)
    ci = {k: np.nanpercentile(macro[:, i], [2.5, 97.5])
          for i, k in enumerate(['macro_qwk', 'macro_auc', 'sens', 'spec', 'ppv', 'f1'])}
    per_ci = {}
    if n_per:
        for col in LABEL_COLS:
            g = long_df[long_df.condition_level == col]
            sg = {s: x for s, x in g.groupby('study_id')}
            ss = np.array(list(sg))
            ks, aus = [], []
            for _ in range(n_per):
                b = pd.concat([sg[s] for s in rng.choice(ss, len(ss))])
                r = per_output(b)
                ks.append(r['kappa']); aus.append(r['auc'])
            per_ci[col] = (np.nanpercentile(ks, [2.5, 97.5]),
                           np.nanpercentile(aus, [2.5, 97.5]) if np.isfinite(aus).any() else (np.nan, np.nan))
    return ci, per_ci


# Verbatim from LumbarNet-25 train.py (lochanshrestha-dev/lumbar-spine-grad-cam-classification),
# added 15 Dec 2026 for the Phase 2 reference loss. Needs torch.
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from typing import Optional  # noqa: E402


class OrdinalCrossEntropyLoss(nn.Module):
    """
    CrossEntropy scaled by ordinal distance between predicted and true class.

    Distance weight matrix (symmetric):
        pred:  0    1    2
    true: 0 [1.0, 1.5, 2.0]
          1 [1.5, 1.0, 1.5]
          2 [2.0, 1.5, 1.0]
    """
    def __init__(
        self,
        class_weights: Optional[torch.Tensor] = None,
        ignore_index: int = -1,
    ):
        super().__init__()
        self.ignore_index  = ignore_index
        self.class_weights = class_weights
        w = torch.tensor([[1.0, 1.5, 2.0],
                          [1.5, 1.0, 1.5],
                          [2.0, 1.5, 1.0]])
        self.register_buffer('dist_weights', w)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits:  [N, 3]
            targets: [N]
        Returns:
            scalar loss
        """
        mask = targets != self.ignore_index
        if mask.sum() == 0:
            return logits.sum() * 0.0
        lg = logits[mask]
        tg = targets[mask]
        ce       = F.cross_entropy(lg, tg, weight=self.class_weights, reduction='none')
        pred_cls = lg.argmax(dim=1)
        dist_w   = self.dist_weights.to(tg.device)[tg, pred_cls]
        return (ce * dist_w).mean()
