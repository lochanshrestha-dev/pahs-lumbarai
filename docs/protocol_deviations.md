# Protocol deviations

Deviations from protocol v5 (`PAHS-LumbarAI_Protocol_v5.md`) decided during Phase 2. The protocol text is not edited. Phase 1 deviations are listed in `phase1_report.md`.

## 1. Segmentation boundary rule triggered, segmenter not switched (PI, 17 Dec 2026)

**Rule (Section 8, "Segmentation boundary errors").** If disc–vertebra boundary Dice is below 0.85, or QWK at boundary-adjacent levels is at least 0.05 lower than at other levels, switch stage 1b to a SPINEPS-style two-phase segmenter. Either condition alone triggers it.

**Definition.** The protocol does not name the boundary-adjacent levels. The PI defined them on 17 Dec 2026 as L1–L2 and L5–S1 together, against L2–L3, L3–L4 and L4–L5, with L5–S1 also reported separately. The definition was set after the per-level validation results had been seen. L5–S1 alone would also have met the threshold.

**What happened.** The QWK condition was met on validation (296 studies, 3 seeds per arm, seed means, 2,000 bootstrap resamples):

| QWK drop (95% CI) | nnU-Net crops | Coordinate crops | Difference |
|---|---|---|---|
| L1–L2 and L5–S1 (the rule) | 0.090 (0.035 to 0.157) | 0.060 (−0.001 to 0.138) | 0.029 (−0.029 to 0.080) |
| L5–S1 alone | 0.110 (0.044 to 0.173) | 0.072 (0.000 to 0.152) | 0.038 (−0.031 to 0.099) |
| L1–L2 alone | 0.069 (−0.018 to 0.183) | 0.049 (−0.057 to 0.195) | 0.020 (−0.074 to 0.099) |

The Dice condition was not met: boundary surface Dice on held-out SPIDER was 0.856 to 0.893 across levels. That measure replaced an earlier band Dice on 9 Dec 2026, after the band Dice had scored below 0.85 (`phase1_report.md`).

**Deviation.** The nnU-Net localizer is kept. Stage 1b is not switched to a SPINEPS-style segmenter at this point.

**Reason.** The rule is meant to catch segmentation errors. The coordinate crops use no segmentation and show a drop of 0.060 at the same levels, and the extra drop with nnU-Net is not clearly different from zero. The evidence does not show that segmentation causes the drop.

**Limits of that reason.** The interval for the extra drop is wide, so a segmentation contribution is not ruled out. Overall, nnU-Net crops score 0.075 lower in macro QWK than coordinate crops (CI 0.045 to 0.102), which triggers a separate Section 8 rule. That rule is followed: the gap is a headline limitation of the PAHS results, with no deployment recommendation.

**Timing.** Decided on validation results, before any Stage 2 result on the test set.

**Reporting.** The paper states that the rule was triggered, that it was not followed, and why. The same numbers are reported on test in Task 6.

**On test (17 Dec 2026, reported as promised; the decision is unchanged).** Drop at L1–L2 and L5–S1: nnU-Net 0.106 (CI 0.042 to 0.182), coordinate crops 0.090 (0.031 to 0.173), difference 0.017 (−0.033 to 0.060). L5–S1 alone: 0.140 (0.074 to 0.219), 0.108 (0.037 to 0.206), difference 0.033 (−0.036 to 0.094). The rule is met again, and again mostly without segmentation being involved.

**Reporting to the IRC (decided 18 Dec 2026).** The deviation goes to the PAHS IRC in the protocol 1372 resubmission, before any PAHS data is used. Reason: PAHS will use the nnU-Net pathway, the arm that the triggered rule concerns, so the IRC should approve that pathway knowing the rule was not followed. Proposed text for the resubmission:

> *Deviation from a pre-specified decision rule.* The protocol (Section 8) states that stage 1b switches to a SPINEPS-style segmenter if QWK at boundary-adjacent disc levels is at least 0.05 lower than at other levels. On the public RSNA validation set, the drop at L1–L2 and L5–S1 was 0.090 (95% CI 0.035 to 0.157), and 0.106 (0.042 to 0.182) on its test set, so the rule was triggered. We kept the nnU-Net localizer. The same drop appeared without any segmentation (coordinate crops: 0.060 on validation, 0.090 on test), and the extra drop with nnU-Net was not clearly different from zero (0.029, CI −0.029 to 0.080; on test 0.017, −0.033 to 0.060). The levels counted as boundary-adjacent were defined after per-level validation results had been seen. The nnU-Net pathway scores 0.056 lower in macro QWK than coordinate crops on the RSNA test set (95% CI 0.032 to 0.077), which we report as a main limitation; no deployment recommendation is made, and PAHS results will be reported with this limitation.

## 2. ViT branch and benchmark ensembles run after the test evaluation (PI, 15 and 20 Dec 2026)

**Protocol (Section 5).** Step 5, "Train the ViT branch on the best loss from step 4, then build the benchmark ensembles", comes before step 6 (the segmentation patches) and step 7 (the single test evaluation).

**Deviation.**
- **Timing.** Step 5 was deferred on 15 Dec 2026 (Phase 2 plan, PI decisions) until after the test evaluation, and runs after Phase 2 as Objective 7 (`objective7_plan.md`, from 20 Dec 2026).
- **Arm.** It runs on the nnU-Net bundles (the Phase 2 Task 5 arm) instead of the coordinate patches that step 5's place before step 6 implies (PI, 20 Dec 2026).

**Reason.** The ViT and the ensembles are a benchmark only (Section 4.4) and no Phase 2 decision depended on them, so the main result came first. The nnU-Net arm is the pathway used at PAHS and the one submitted to the RSNA hidden test (S1–S4), so the benchmark is measured on that arm.

**Consequence.** The ViT and the ensembles are never evaluated on our 296-study test split, which was used once in Phase 2 Task 6 and stays closed. Their results are validation results, plus late submissions on the RSNA hidden test under a dated amendment to `rsna_hidden_test_plan.md`. Section 6.2's "loss and ensemble ablations" are therefore reported on validation and on the hidden test, not on our test split.

**Reporting.** The paper states that step 5 ran after the test evaluation, on the nnU-Net arm, and that its results don't enter the H1 / H2 analysis.

## Reporting to PAHS-IRC

**23 Dec 2026.** Both deviations were reported to PAHS-IRC by the PI on 23 December 2026, together with the amendment request (registration no. 10620261372).
