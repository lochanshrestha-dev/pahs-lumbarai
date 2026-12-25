# Cropping vs localization report

**Signed off by the PI, 25 December 2026.**

This is the write-up (Task 5) of `cropping_analysis_plan.md` and its amendment 1, `cropping_analysis_amendment1.md`, both signed on 23 December 2026. It uses public RSNA LumbarDISC data only.

**It is exploratory, unadjusted, on validation only, and was planned and run after the test evaluation of 17 December 2026.** The test set and the RSNA hidden test stayed closed.

**Summary**
- **Main result.** Arm 3 (nnU-Net crop) scored higher than arm 1 (uncropped): macro QWK +0.177 (+0.140 to +0.210). "The localized-crop input improves grading in this setup. This combines the crop, finer detail and slice choice."
- **Share of the gain over LumbarNet-25:** 87% (72% to 104%). "Most of the gain comes from the localized-crop input."
- **Finding the disc.** Arm 3 also beat arm 2, the same-sized crop at an average position: +0.105 (+0.070 to +0.140). "Finding the patient's own disc matters."
- **Detail.** "Cropping helps beyond added detail" can be claimed: arm 3L − arm 1S was +0.116 (+0.085 to +0.149). The crop's finer detail itself made little difference (arm 3 − arm 3L, −0.014 (−0.033 to +0.007)).
- **The rest of the setup.** Arm 1 against LumbarNet-25 was inconclusive: +0.026 (−0.007 to +0.061).
- **Unplanned observation.** Every new model had lower Severe sensitivity than LumbarNet-25 at the top grade, with higher specificity. The gap was largest for arm 1.

## Question

How much of the gain over the single-stage model comes from cropping to the disc, and how much from the rest of the new setup?

## What was compared

| Arm | In-plane view | Position and slices come from | Runs |
|---|---|---|---|
| LumbarNet-25 | its own whole-image input | its own method | 1, reused |
| 1. Uncropped | whole image, padded to a square | training averages | 3 new |
| 1S. Uncropped at arm 3's slices | whole image, as arm 1 | slices as arm 3 | 3 new |
| 2. Naive crop | ±30 mm | training averages, same slices as arm 1 | 3 new |
| 3L. Low-detail nnU-Net crop | ±30 mm, at arm 1's pixel size | as arm 3 | 3 new |
| 3. nnU-Net crop | ±30 mm | the patient's own disc, found automatically | 3, reused |
| 4. Coordinate crop | ±30 mm | the patient's own disc, from RSNA coordinates | 3, reused |

- **Same in all six arms:** EfficientNet-B4, loss, class weights, learning rate and schedule, batch size, stopping rule, seeds 42 / 43 / 44, and the 6,915 training and 1,480 validation study-levels.
- **Validation:** 296 studies, 7,286 labels, 438 of them Severe. Intervals are 95%, from 2,000 paired bootstrap resamples of studies, on seed means.
- **Four-stack repeat:** the same analysis on the 1,324 of 1,480 study-levels (6,615 labels) where every arm has all four image stacks. LumbarNet-25 has no stacks and is scored on the same labels.

## Macro QWK comparisons

| | Comparison | All labels | Four-stack repeat | Range met, in both analyses |
|---|---|---|---|---|
| **Main** | **3 − 1** | **+0.177 (+0.140 to +0.210)** | +0.168 (+0.132 to +0.201) | At least 0.04, interval above zero |
| Secondary | 1 − LumbarNet-25 | +0.026 (−0.007 to +0.061) | +0.026 (−0.006 to +0.060) | Interval includes zero, upper end 0.04 or more |
| Secondary | 2 − 1 | +0.072 (+0.026 to +0.113) | +0.073 (+0.034 to +0.109) | At least 0.04, interval above zero |
| Secondary | 3 − 2 | +0.105 (+0.070 to +0.140) | +0.095 (+0.064 to +0.126) | At least 0.04, interval above zero |
| Secondary | 4 − 1 | +0.252 (+0.215 to +0.285) | +0.245 (+0.205 to +0.276) | At least 0.04, interval above zero |
| Secondary | 4 − 2 | +0.180 (+0.141 to +0.218) | +0.172 (+0.138 to +0.205) | At least 0.04, interval above zero |
| Secondary | 3L − 1 | +0.191 (+0.156 to +0.220) | +0.180 (+0.146 to +0.209) | At least 0.04, interval above zero |
| Secondary | 3 − 3L | −0.014 (−0.033 to +0.007) | −0.012 (−0.033 to +0.012) | Interval includes zero, upper end below 0.04 |
| Secondary (amendment 1) | 1S − 1 | +0.075 (+0.038 to +0.109) | +0.077 (+0.040 to +0.111) | At least 0.04, interval above zero |
| Secondary (amendment 1) | 3 − 1S | +0.102 (+0.065 to +0.140) | +0.091 (+0.053 to +0.132) | At least 0.04, interval above zero |
| Secondary (amendment 1) | 3L − 1S | +0.116 (+0.085 to +0.149) | +0.103 (+0.070 to +0.137) | At least 0.04, interval above zero |

Every comparison met the same range in both analyses.

### Signed readings

The table above gives the plan's own wording for the range each result met. The plan also gives a full reading for these, quoted word for word:

| Result | Signed reading |
|---|---|
| Arm 3 − arm 1 (main) | "The localized-crop input improves grading in this setup. This combines the crop, finer detail and slice choice" |
| Share of the gain | "most of the gain comes from the localized-crop input" |
| Arm 3 − arm 2 | "finding the patient's own disc matters" |
| Arm 3L − arm 1S, with the main result (amendment 1) | "Cropping helps beyond added detail". "3L and 1S use the same slices and the same pixel size, so this gain includes neither detail nor slice choice." |
| Arm 1 − LumbarNet-25 | "Inconclusive" |

The plan's five full readings were written for arm 3 − arm 1 and speak of the localized crop. Repeating them for comparisons about something else, such as slices or detail, would misstate the result. For those, only the range met is given. Arm 3 − arm 3L is one of them: its range is the one the plan reads as "Cropping adds little; the gain comes from the rest of the setup", but both of those arms are cropped, so what added little here is the finer detail.

### Share of the gain from the localized-crop input

(arm 3 − arm 1) / (arm 3 − LumbarNet-25):
- **All labels:** 87% (72% to 104%)
- **Four-stack repeat:** 87% (71% to 104%)

Both intervals are wholly above 50%, as the reading requires. They pass 100% because arm 1 scored below LumbarNet-25 in some resamples.

### Slices, crop and detail

- Giving the uncropped arm the slices of arm 3 added +0.075 (+0.038 to +0.109). This includes which stacks are missing.
- Adding the crop and its finer detail, at the same slices, added +0.102 (+0.065 to +0.140).

These two add up to the main difference by arithmetic. That is not proof that the effects are independent: the effects of slices, crop and detail may depend on each other.

## Scores by arm

### All labels

| Arm | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|
| LumbarNet-25 | 0.274 (0.223 to 0.318) | 0.843 (0.811 to 0.865) | 0.653 (0.594 to 0.712) | 0.876 (0.857 to 0.893) |
| 1, uncropped | 0.300 (0.257 to 0.339) | 0.794 (0.767 to 0.816) | 0.408 (0.363 to 0.450) | 0.936 (0.928 to 0.944) |
| 1S, uncropped at arm 3's slices | 0.375 (0.326 to 0.415) | 0.835 (0.810 to 0.860) | 0.461 (0.407 to 0.512) | 0.951 (0.943 to 0.959) |
| 2, naive crop | 0.372 (0.333 to 0.401) | 0.845 (0.822 to 0.863) | 0.453 (0.404 to 0.497) | 0.948 (0.941 to 0.955) |
| 3L, low-detail nnU-Net crop | 0.491 (0.447 to 0.521) | 0.900 (0.881 to 0.911) | 0.512 (0.457 to 0.560) | 0.959 (0.953 to 0.965) |
| 3, nnU-Net crop | 0.477 (0.433 to 0.508) | 0.895 (0.877 to 0.908) | 0.547 (0.496 to 0.594) | 0.953 (0.946 to 0.959) |
| 4, coordinate crop | 0.552 (0.504 to 0.587) | 0.914 (0.895 to 0.925) | 0.568 (0.517 to 0.613) | 0.962 (0.956 to 0.967) |

### Four-stack repeat

| Arm | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|
| LumbarNet-25 | 0.278 (0.225 to 0.326) | 0.842 (0.809 to 0.866) | 0.664 (0.602 to 0.720) | 0.869 (0.849 to 0.888) |
| 1, uncropped | 0.304 (0.261 to 0.342) | 0.806 (0.780 to 0.826) | 0.416 (0.372 to 0.460) | 0.933 (0.924 to 0.941) |
| 1S, uncropped at arm 3's slices | 0.381 (0.329 to 0.425) | 0.846 (0.821 to 0.868) | 0.472 (0.418 to 0.523) | 0.948 (0.939 to 0.955) |
| 2, naive crop | 0.376 (0.335 to 0.405) | 0.851 (0.825 to 0.870) | 0.463 (0.417 to 0.507) | 0.945 (0.937 to 0.952) |
| 3L, low-detail nnU-Net crop | 0.484 (0.441 to 0.513) | 0.899 (0.880 to 0.912) | 0.523 (0.468 to 0.573) | 0.956 (0.949 to 0.963) |
| 3, nnU-Net crop | 0.472 (0.428 to 0.502) | 0.896 (0.877 to 0.909) | 0.554 (0.501 to 0.602) | 0.949 (0.942 to 0.956) |
| 4, coordinate crop | 0.549 (0.499 to 0.581) | 0.915 (0.895 to 0.926) | 0.577 (0.529 to 0.622) | 0.959 (0.952 to 0.965) |

Severe sensitivity and specificity are pooled over all 25 outputs, at the top grade.

## Differences in Severe AUC, sensitivity and specificity

The signed reading rules cover macro QWK only, so none is applied here.

### All labels

| Comparison | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|
| 3 − 1 (main) | +0.101 (+0.078 to +0.124) | +0.139 (+0.089 to +0.195) | +0.017 (+0.010 to +0.023) |
| 1 − LumbarNet-25 | −0.049 (−0.075 to −0.016) | −0.245 (−0.304 to −0.187) | +0.060 (+0.047 to +0.075) |
| 2 − 1 | +0.051 (+0.025 to +0.078) | +0.045 (−0.004 to +0.096) | +0.012 (+0.006 to +0.019) |
| 3 − 2 | +0.050 (+0.033 to +0.069) | +0.094 (+0.051 to +0.137) | +0.004 (0.000 to +0.010) |
| 4 − 1 | +0.120 (+0.095 to +0.143) | +0.160 (+0.114 to +0.205) | +0.026 (+0.020 to +0.032) |
| 4 − 2 | +0.069 (+0.049 to +0.086) | +0.115 (+0.074 to +0.155) | +0.013 (+0.009 to +0.018) |
| 3L − 1 | +0.106 (+0.082 to +0.128) | +0.104 (+0.055 to +0.155) | +0.023 (+0.017 to +0.030) |
| 3 − 3L | −0.004 (−0.013 to +0.006) | +0.035 (−0.003 to +0.071) | −0.006 (−0.010 to −0.002) |
| 1S − 1 | +0.041 (+0.016 to +0.071) | +0.053 (+0.009 to +0.101) | +0.015 (+0.009 to +0.021) |
| 3 − 1S | +0.061 (+0.036 to +0.082) | +0.086 (+0.040 to +0.133) | +0.002 (−0.004 to +0.007) |
| 3L − 1S | +0.065 (+0.039 to +0.084) | +0.051 (+0.006 to +0.098) | +0.008 (+0.003 to +0.013) |

### Four-stack repeat

| Comparison | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|
| 3 − 1 (main) | +0.090 (+0.069 to +0.112) | +0.137 (+0.082 to +0.192) | +0.017 (+0.010 to +0.024) |
| 1 − LumbarNet-25 | −0.036 (−0.062 to −0.006) | −0.247 (−0.304 to −0.188) | +0.063 (+0.048 to +0.078) |
| 2 − 1 | +0.044 (+0.022 to +0.069) | +0.047 (+0.002 to +0.096) | +0.012 (+0.006 to +0.019) |
| 3 − 2 | +0.046 (+0.027 to +0.063) | +0.091 (+0.046 to +0.133) | +0.004 (−0.001 to +0.010) |
| 4 − 1 | +0.109 (+0.087 to +0.129) | +0.161 (+0.115 to +0.205) | +0.026 (+0.020 to +0.033) |
| 4 − 2 | +0.064 (+0.044 to +0.081) | +0.115 (+0.074 to +0.154) | +0.014 (+0.009 to +0.019) |
| 3L − 1 | +0.093 (+0.072 to +0.114) | +0.107 (+0.057 to +0.156) | +0.024 (+0.016 to +0.031) |
| 3 − 3L | −0.003 (−0.012 to +0.007) | +0.031 (−0.008 to +0.068) | −0.007 (−0.011 to −0.003) |
| 1S − 1 | +0.040 (+0.016 to +0.069) | +0.056 (+0.011 to +0.101) | +0.015 (+0.008 to +0.022) |
| 3 − 1S | +0.050 (+0.026 to +0.071) | +0.081 (+0.034 to +0.129) | +0.002 (−0.004 to +0.008) |
| 3L − 1S | +0.053 (+0.028 to +0.074) | +0.051 (+0.003 to +0.099) | +0.009 (+0.003 to +0.014) |

## Macro QWK by level

Seed means, all labels. No intervals were computed by level.

| Arm | L1–L2 | L2–L3 | L3–L4 | L4–L5 | L5–S1 |
|---|---|---|---|---|---|
| LumbarNet-25 | 0.223 | 0.308 | 0.403 | 0.237 | 0.198 |
| 1, uncropped | 0.193 | 0.293 | 0.398 | 0.380 | 0.235 |
| 1S, uncropped at arm 3's slices | 0.298 | 0.352 | 0.452 | 0.452 | 0.320 |
| 2, naive crop | 0.313 | 0.340 | 0.436 | 0.470 | 0.302 |
| 3L, low-detail nnU-Net crop | 0.415 | 0.497 | 0.558 | 0.554 | 0.432 |
| 3, nnU-Net crop | 0.444 | 0.471 | 0.519 | 0.549 | 0.403 |
| 4, coordinate crop | 0.528 | 0.550 | 0.569 | 0.610 | 0.504 |

## Results by seed

All labels.

| Arm | Seed | Macro QWK | Severe AUC | Severe sensitivity | Severe specificity |
|---|---|---|---|---|---|
| LumbarNet-25 | single model | 0.274 | 0.843 | 0.653 | 0.876 |
| 1, uncropped | 42 | 0.287 | 0.799 | 0.466 | 0.911 |
| 1, uncropped | 43 | 0.290 | 0.784 | 0.340 | 0.947 |
| 1, uncropped | 44 | 0.323 | 0.800 | 0.418 | 0.950 |
| 1S, uncropped at arm 3's slices | 42 | 0.371 | 0.821 | 0.450 | 0.957 |
| 1S, uncropped at arm 3's slices | 43 | 0.388 | 0.840 | 0.459 | 0.945 |
| 1S, uncropped at arm 3's slices | 44 | 0.366 | 0.844 | 0.475 | 0.951 |
| 2, naive crop | 42 | 0.374 | 0.849 | 0.420 | 0.953 |
| 2, naive crop | 43 | 0.367 | 0.851 | 0.463 | 0.946 |
| 2, naive crop | 44 | 0.375 | 0.835 | 0.475 | 0.946 |
| 3L, low-detail nnU-Net crop | 42 | 0.488 | 0.902 | 0.537 | 0.957 |
| 3L, low-detail nnU-Net crop | 43 | 0.487 | 0.895 | 0.495 | 0.959 |
| 3L, low-detail nnU-Net crop | 44 | 0.498 | 0.902 | 0.505 | 0.961 |
| 3, nnU-Net crop | 42 | 0.468 | 0.899 | 0.550 | 0.957 |
| 3, nnU-Net crop | 43 | 0.480 | 0.890 | 0.521 | 0.960 |
| 3, nnU-Net crop | 44 | 0.483 | 0.897 | 0.571 | 0.941 |
| 4, coordinate crop | 42 | 0.541 | 0.921 | 0.594 | 0.958 |
| 4, coordinate crop | 43 | 0.559 | 0.910 | 0.557 | 0.961 |
| 4, coordinate crop | 44 | 0.557 | 0.912 | 0.553 | 0.966 |

## Observation that was not planned: Severe sensitivity

**This was noticed after the results were seen. The plan has no question, comparison or reading rule for it, so it supports no claim.**

At the top grade, LumbarNet-25 called more of the 438 Severe labels Severe than any of the six arms did: sensitivity 0.653, against 0.408 for arm 1 and 0.568 for arm 4, the best of the six. Its specificity was the lowest of all, 0.876 against 0.936 to 0.962.

- **Arm 1 against LumbarNet-25:** sensitivity −0.245 (−0.304 to −0.187), specificity +0.060 (+0.047 to +0.075). Severe AUC was also lower, −0.049 (−0.075 to −0.016), so the lower sensitivity is not only a matter of where the cut-off falls.
- **Arms 3L, 3 and 4** had lower sensitivity than LumbarNet-25 but a higher Severe AUC (0.895 to 0.914 against 0.843). That fits a more cautious cut-off. It was not tested here, and no intervals were computed for these arms against LumbarNet-25.
- **Cropping raised sensitivity within the new setup:** arm 3 − arm 1 was +0.139 (+0.089 to +0.195).

A gain in macro QWK therefore does not mean that more Severe disease is caught at the top grade.

## Limits

1. **Exploratory and unadjusted.** There are eleven comparisons and no correction for multiple testing.
2. **Validation only.** Validation also set each model's stopping point, so all scores lean high. No result is confirmed on the test set.
3. **Run after the test evaluation.** The scores of arms 3 and 4 and of LumbarNet-25 were already known, on validation and on test, when the plan was written.
4. **Three seeds per arm, and one LumbarNet-25.** The intervals cover studies, not training runs.
5. **Arm 1 is not the best possible whole-image model.** The network was designed for crops, and the level is given only as a label after the image features are pooled. The learning rate and schedule were fixed when only crops were in use, and were not retuned. Arm 1's pixels are also coarser: a median of 2.2 mm sagittal, against 0.47 mm in the crops. The main result may therefore overstate what cropping would add to a well-designed whole-image model. Arm 1S shares these limits, except for its slices.
6. **Arm 3 − arm 1 is not the effect of the crop alone.** It combines the crop, finer detail and slice choice. Arm 3 − arm 2 also includes picking better slices.
7. **Arms 1 and 2 get some localization for free.** Many axial scans are already angled to each disc by the technologist, so the value of localization may be underestimated.
8. **Arm 1 − LumbarNet-25 cannot be credited to one cause.** The two differ in input size, image layout, network structure, batch size, learning rate, training length and number of seeds.

## How it was run

- **Amendment 1** added arm 1S after the Task 1 inputs showed that arms 1 and 3 often use different slices. It was signed before any training in this analysis, with no scores seen for arms 1, 2, 3L or 1S.
- **Erratum:** the plan first said that arm 1's sagittal images are identical at all five levels. That was wrong, and is corrected below its signature.
- **Smoke run:** passed. Arm 3, seed 42, gave the six 16 December losses exactly. Version 1 did not record the Kaggle image; version 2, pinned to the notebook's original image, gave the same results and recorded it. All 12 training runs used that image.
- **Training:** all 12 runs finished (11.1 T4-hours). None failed, was resumed or was repeated.
- **Comparison:** run once, on 25 December 2026, with `scripts/compare_cropping.py` at df59a06. No bug was found and nothing was rerun. Before the new arms were scored, arm 3 reproduced 0.477, arm 4 0.552 and LumbarNet-25 0.274.
- **Two steps out of order.** The script was committed before it read any predictions, but was pushed to GitHub only after the run. The hashes of the 12 new prediction files were checked before the run; those of the seven reused files (arms 3 and 4, LumbarNet-25) were checked after it. All 19 match their records.

## Where things are

- Plan, dated records and prediction-file hashes: `cropping_analysis_plan.md`. Amendment: `cropping_analysis_amendment1.md`.
- Result tables: `outputs/cropping_compare/` (local, not in the repository).
- The hand segmentation for the localizer Dice is a separate check in the same plan. It has not started and is not part of this report.

## Sign-off

Signed off by the PI, Dr. Lochan Shrestha, 25 December 2026. Text as committed at 4947d26; only the status line and this section changed with the signature.
