"""Fixed facts from protocol v5 and the IRC submission.

Nothing in here should be edited to make a check pass. If code or data
disagree with a value below, stop and flag it to the PI.
"""

# --- Label schema -----------------------------------------------------------
CONDITIONS = [
    "spinal_canal_stenosis",
    "left_neural_foraminal_narrowing",
    "right_neural_foraminal_narrowing",
    "left_subarticular_stenosis",
    "right_subarticular_stenosis",
]
LEVELS = ["l1_l2", "l2_l3", "l3_l4", "l4_l5", "l5_s1"]

# Same order as LumbarNet-25 (condition-major). 25 outputs.
LABEL_COLS = [f"{c}_{l}" for c in CONDITIONS for l in LEVELS]

# Three classes, never four.
LABEL_MAP = {"Normal/Mild": 0, "Moderate": 1, "Severe": 2}
N_CLASSES = 3
IGNORE_INDEX = -1

LATERALITY_COLS = [c for c in LABEL_COLS if c.startswith(("left_", "right_"))]

# Swapping left and right is the only legal companion to a horizontal flip.
LR_SWAP = {
    c: (c.replace("left_", "right_", 1) if c.startswith("left_")
        else c.replace("right_", "left_", 1) if c.startswith("right_") else c)
    for c in LABEL_COLS
}

# Coordinate-file spellings -> our names
COORD_CONDITION_MAP = {
    "Spinal Canal Stenosis": "spinal_canal_stenosis",
    "Left Neural Foraminal Narrowing": "left_neural_foraminal_narrowing",
    "Right Neural Foraminal Narrowing": "right_neural_foraminal_narrowing",
    "Left Subarticular Stenosis": "left_subarticular_stenosis",
    "Right Subarticular Stenosis": "right_subarticular_stenosis",
}
COORD_LEVEL_MAP = {"L1/L2": "l1_l2", "L2/L3": "l2_l3", "L3/L4": "l3_l4",
                   "L4/L5": "l4_l5", "L5/S1": "l5_s1"}

# --- Split --------------------------------------------------------------------
SPLIT_SEED = 42
VAL_FRAC = 0.15
TEST_FRAC = 0.15
N_STUDIES_TRAIN_CSV = 1975          # competition train.csv (the 1,383/296/296 base)
EXPECTED_SPLIT_SIZES = {"train": 1383, "val": 296, "test": 296}
EXPECTED_SEVERE_COUNTS = {"train": 2146, "val": 438, "test": 505}
EXPECTED_TEST_ANNOTATED = 7285

# Inverse-frequency, pooled over the training partition: total / (3 * count_k)
EXPECTED_CLASS_WEIGHTS = (0.43, 2.08, 5.32)

# --- Evaluation -----------------------------------------------------------------
BOOTSTRAP_HEADLINE = 2000
BOOTSTRAP_PER_OUTPUT = 1000
BOOTSTRAP_SEED = 42
SEVERE_TARGET_SENSITIVITY = 0.90    # secondary operating point, tuned on validation
MIN_SEEDS_PER_ARM = 3

# LumbarNet-25 on the 296-patient test set (manuscript PONE-D-26-39662R1).
BASELINE = {
    "macro_qwk": 0.326, "macro_qwk_ci": (0.282, 0.365),
    "macro_qwk_l2l3_to_l4l5": 0.361,
    "macro_auc_severe": 0.821, "macro_auc_severe_ci": (0.797, 0.844), "n_auc_severe": 23,
    "macro_auc_mod_or_worse": 0.785, "macro_auc_mod_or_worse_ci": (0.762, 0.808),
    "l4l5_canal_qwk": 0.380, "l4l5_canal_auc": 0.809,
    "l4l5_canal_fpr": 0.394, "l4l5_canal_sens": 0.905, "l4l5_canal_spec": 0.606,
    "pooled_severe": {"sens": 0.653, "spec": 0.862, "ppv": 0.260, "f1": 0.372},
    # rows = reference N/M, Mod, Sev; cols = predicted
    "pooled_confusion": [[3786, 1207, 502], [297, 552, 436], [42, 133, 330]],
}

# The manuscript CIs above came from a bootstrap run other than the published
# LumbarNet-25 evaluate.py. That script (seed 42, 2000/1000 resamples) gives the
# values below, and this repo's bootstrap.py reproduces them exactly (checked on
# Kaggle, 6 Dec 2026). Task 3 was signed off by the PI on the exact point
# estimates, with manuscript CIs accepted within CI_TOLERANCE.
BASELINE_CI_EVALUATE_PY = {
    "macro_qwk": (0.279, 0.362), "macro_auc_severe": (0.796, 0.843),
    "macro_auc_mod_or_worse": (0.762, 0.808),
    "l4l5_canal_qwk": (0.287, 0.466), "l4l5_canal_auc": (0.738, 0.871),
}
CI_TOLERANCE = 0.01

# --- Pre-registered decision thresholds --------------------------------------
THRESHOLDS = {
    "ordinal_loss_min_gain": 0.04,          # CORN/CORAL vs CE, paired CI excluding 0
    "boundary_dice_fallback": 0.85,         # below -> SPINEPS-style segmenter
    "boundary_level_qwk_drop": 0.05,
    "localization_gap_headline": 0.05,      # coord vs nnU-Net mean QWK
    "pahs_dice_vertebrae": 0.80,
    "pahs_dice_discs": 0.75,
    "pahs_generalization_drop": 0.10,
}
