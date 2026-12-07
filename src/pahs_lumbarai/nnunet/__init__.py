"""Stage 1 localizer: SPIDER -> nnU-Net v2 conversion, training glue, held-out Dice.

    spider.py               label map, reorientation, conversion, patient-grouped folds
    nnUNetTrainer_PAHS.py   the trainer (copied into nnunetv2 at run time)
    run.py                  nnU-Net folders, trainer install, resume across Kaggle sessions
    dice.py                 per-structure and disc-vertebra boundary Dice

Scripts: scripts/spider_to_nnunet.py (Kaggle CPU), scripts/train_nnunet.py and
scripts/eval_spider.py (Kaggle GPU). Inference on LumbarDISC is Task 6.
"""
