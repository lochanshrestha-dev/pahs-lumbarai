"""nnU-Net trainer for PAHS-LumbarAI Task 5.

nnU-Net finds trainers by class name inside its own package, for training and
for prediction, so this file is copied into nnunetv2/training/nnUNetTrainer/
by ``pahs_lumbarai.nnunet.run.install_trainer``. It must import nothing from
pahs_lumbarai.

Differences from the default nnUNetTrainer, and nothing else:

* 250 epochs (PI, 7 Dec 2026: one fold at 250 epochs first).
* Mirroring only across left-right. The classes have no laterality, so a
  left-right flip keeps every label correct; flips along the other two axes
  would turn the spine upside down or back to front, which no scan shows.
  The same axis is used for test-time mirroring.
* Kaggle sessions stop at 12 h. If PAHS_NNUNET_STOP_AT (unix seconds) is set
  and the next epoch would not finish before it, the trainer saves
  checkpoint_latest.pth and exits with code 75. ``nnUNetv2_train ... --c``
  resumes from there in the next session. Checkpoints are also written every
  10 epochs, so a hard kill loses at most 10.
"""
import os
from time import time

import torch
from batchgenerators.utilities.file_and_folder_operations import join

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

EXIT_PAUSED = 75
LR_NUMPY_AXIS = 2      # after reorientation to LPS, numpy axes are (S-I, A-P, L-R)


class nnUNetTrainer_PAHS250(nnUNetTrainer):
    # nnU-Net records __init__ arguments by introspection: keep the base signature exactly
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                 device: torch.device = torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250
        self.save_every = 10
        self._stop_at = float(os.environ.get("PAHS_NNUNET_STOP_AT", "inf"))

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rot, dummy2d, init_patch, _ = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        tf = list(self.plans_manager.transpose_forward)
        mirror_axes = (tf.index(LR_NUMPY_AXIS),)
        self.inference_allowed_mirroring_axes = mirror_axes
        self.print_to_log_file(f"PAHS: mirroring only across left-right, axis {mirror_axes} "
                               f"(transpose_forward {tf})")
        return rot, dummy2d, init_patch, mirror_axes

    def on_epoch_end(self):
        log = self.logger.my_fantastic_logging
        last = self.current_epoch == self.num_epochs - 1
        pause = False
        if not last and self._stop_at != float("inf"):
            # epoch duration: this epoch's start to now (end timestamp is logged in super)
            dur = time() - log["epoch_start_timestamps"][-1]
            pause = time() + 1.3 * dur > self._stop_at
        if pause:
            # same call nnU-Net makes for its periodic save, before current_epoch += 1
            self.save_checkpoint(join(self.output_folder, "checkpoint_latest.pth"))
        super().on_epoch_end()
        if pause:
            self.print_to_log_file(f"PAHS: session time budget reached after epoch "
                                   f"{self.current_epoch - 1}; checkpoint_latest.pth saved, "
                                   f"resume with --c")
            os._exit(EXIT_PAUSED)
