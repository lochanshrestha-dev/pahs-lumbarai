# Decisions towards protocol v6

Dated PI decisions, recorded here so that the signed plans stay as signed.

## 23 Dec 2026: intended PAHS grader (PI, Dr. Lochan Shrestha)

**Decision.** The PI intends to propose **E2** (the three ViT-S/16 seeds, each with its frozen temperature, scaled probabilities averaged) as the PAHS grader in protocol v6, with the **single EfficientNet-B4** as a pre-specified comparator, **whatever S6 scores**. It is subject to a feasibility check on PAHS hardware.

**Status.** This is an intention, not an adoption. The signed Objective 7 plan (`objective7_plan.md`) is unchanged, and under it and protocol v5 Section 4.4 the deployable model is still the single EfficientNet-B4.

**What was known when this was recorded** (23 Dec 2026, 03:45 UTC):
- S6 (E3) had been neither submitted nor scored; its notebook was running on the example study.
- S5 (E2) had been scored (private 0.525510, public 0.435575), as had S1–S4, and the Objective 7 validation comparison was complete. The intention was therefore formed with those results known.
- The Severe and L4–L5 canal operating characteristics of the B4 and ViT seeds, E1 and E2 on validation, which the PI asked for in the same message, had not yet been reported for this decision.

### Severe calls on validation (added 23 Dec 2026, after the decision above was committed at aeb6e1b)

Requested by the PI with the decision; report only. From the six saved validation prediction files behind the signed Objective 7 freeze file (296 studies, 7,286 labels, 438 Severe; L4–L5 canal 296 labels, 34 Severe). nnU-Net arm, Severe called when it is the argmax. B4 and ViT are means of three seeds; E1 and E2 average the three seeds' scaled probabilities. 95% CI from the paired study bootstrap, 2,000 resamples. The test split was not read. Script: `scripts/severe_operating_o7.py`; tables in `outputs/protocol_v6_severe_val/`.

| | B4 | ViT | E1 (3 B4) | E2 (3 ViT) |
|---|---|---|---|---|
| Severe sensitivity | 0.547 (0.496 to 0.594) | 0.608 (0.556 to 0.653) | 0.582 (0.526 to 0.632) | 0.635 (0.575 to 0.688) |
| Severe specificity | 0.953 (0.946 to 0.959) | 0.954 (0.947 to 0.961) | 0.957 (0.950 to 0.965) | 0.956 (0.949 to 0.963) |
| Severe PPV | 0.430 (0.382 to 0.473) | 0.458 (0.412 to 0.502) | 0.466 (0.417 to 0.511) | 0.481 (0.434 to 0.527) |
| L4–L5 canal sensitivity | 0.686 (0.546 to 0.814) | 0.755 (0.625 to 0.871) | 0.676 (0.515 to 0.828) | 0.794 (0.647 to 0.919) |
| L4–L5 canal false-positive rate | 0.087 (0.059 to 0.115) | 0.067 (0.044 to 0.091) | 0.092 (0.059 to 0.126) | 0.065 (0.037 to 0.095) |

| Difference | ViT − B4 | E2 − E1 | E2 − B4 (seed mean) |
|---|---|---|---|
| Severe sensitivity | +0.061 (+0.022 to +0.098) | +0.053 (+0.010 to +0.097) | +0.088 (+0.044 to +0.132) |
| Severe specificity | +0.001 (−0.003 to +0.005) | −0.001 (−0.007 to +0.004) | +0.003 (−0.002 to +0.008) |
| Severe PPV | +0.028 (+0.003 to +0.054) | +0.015 (−0.020 to +0.050) | +0.051 (+0.021 to +0.082) |
| L4–L5 canal sensitivity | +0.069 (−0.058 to +0.200) | +0.118 (−0.061 to +0.303) | +0.108 (−0.048 to +0.269) |
| L4–L5 canal false-positive rate | −0.019 (−0.041 to +0.004) | −0.027 (−0.061 to +0.004) | −0.022 (−0.052 to +0.008) |

- The ViT arm differs from the B4 arm in both the encoder and the peak learning rate.
- These figures are optimistic in absolute terms: validation also chose each model's stopping epoch, and the temperatures used in E1 and E2 were fitted on it.
- E2 − B4 combines two changes, the ViT arm and averaging three models. E2 − E1 holds the averaging constant.

## 23 Dec 2026, second note: the comparator (PI, Dr. Lochan Shrestha)

**Decision.** The main PAHS comparator is **E1** (the three EfficientNet-B4 nnU-Net seeds, each with its frozen temperature, scaled probabilities averaged), with the **single-B4 seed mean reported beside it**. This replaces "the single EfficientNet-B4" as the pre-specified comparator in the first 23 Dec note above; that note is left as written. The rest of it stands: E2 is the intended grader, whatever S6 scores, subject to the feasibility check on PAHS hardware, and this is an intention, not an adoption.

**What was known when this was recorded:** S6 had not been submitted or scored. S1–S5 and the validation table above were known. The Severe-miss and cross-fitted threshold analyses the PI asked for in the same message had not been run.

### Missed Severe labels and cross-fitted Severe thresholds, E1 and E2, validation (added 23 Dec 2026, after the comparator note was committed at 22ffb5b)

Report only; **no threshold is frozen**, and none of these may be used on other data. Same inputs as the table above; the test split was not read. Script: `scripts/severe_misses_thresholds_o7.py`; tables in `outputs/protocol_v6_severe_val/thresholds/`.

**Where the 438 Severe labels go (argmax):**

| | Severe labels | E1: Severe / Moderate / Normal-Mild | E2: Severe / Moderate / Normal-Mild |
|---|---|---|---|
| Overall | 438 | 255 / 141 / 42 | 278 / 139 / 21 |
| Spinal canal | 62 | 40 / 14 / 8 | 47 / 13 / 2 |
| Left foramen | 56 | 28 / 26 / 2 | 30 / 22 / 4 |
| Right foramen | 60 | 33 / 22 / 5 | 31 / 24 / 5 |
| Left subarticular | 127 | 77 / 37 / 13 | 77 / 44 / 6 |
| Right subarticular | 133 | 77 / 42 / 14 | 93 / 36 / 4 |

**Thresholds aimed at 0.90 sensitivity.** Phase 2 rule (per output, the highest P(Severe) threshold reaching 0.90), tuned on one study-level half (148 studies, seed 42) and scored on the other, both ways. Frozen temperatures; refitting them on the tuning half as well leaves both sensitivities unchanged and moves the other figures by 0.02 false alarms per study or less. Pooled over all 25 outputs, 95% CI from the paired study bootstrap (2,000 resamples):

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Sensitivity | 0.836 (0.794 to 0.872) | 0.852 (0.813 to 0.889) | +0.016 (−0.020 to +0.053) |
| Specificity | 0.829 (0.814 to 0.845) | 0.847 (0.832 to 0.862) | +0.019 (+0.010 to +0.027) |
| PPV | 0.238 (0.209 to 0.265) | 0.263 (0.233 to 0.292) | +0.025 (+0.012 to +0.038) |
| False alarms per study | 3.97 (3.61 to 4.30) | 3.53 (3.20 to 3.88) | −0.43 (−0.62 to −0.23) |
| *Argmax, for comparison:* false alarms per study | 0.99 (0.82 to 1.16) | 1.01 (0.85 to 1.18) | +0.03 (−0.10 to +0.16) |

The CIs hold the tuned thresholds fixed, so they leave out the uncertainty of the thresholds themselves.

**Outputs with too few Severe labels for a stable threshold.** Rule fixed before the results: flagged when either half has fewer than 10 Severe labels, because the 0.90 target then means catching all of them and the threshold is one patient's score. 19 of 25 are flagged, holding 178 of the 438 Severe labels.
- *Fewer than 5 in a half (13):* canal L1–L2, L2–L3, L5–S1; left and right foramen L1–L2, L2–L3, L3–L4; left and right subarticular L1–L2, L2–L3.
- *5 to 9 in the smaller half (6):* canal L3–L4; left foramen L4–L5, L5–S1; right foramen L4–L5; left subarticular L3–L4; right subarticular L5–S1.
- *Not flagged (6):* canal L4–L5; right foramen L5–S1; left subarticular L4–L5, L5–S1; right subarticular L3–L4, L4–L5. On these six, sensitivity is 0.881 (E1) and 0.877 (E2), with 1.60 and 1.21 false alarms per study (difference −0.39, −0.51 to −0.28).

## 23 Dec 2026, third note: no per-output Severe thresholds for PAHS (PI, Dr. Lochan Shrestha)

**Decision.** Per-output Severe thresholds at 0.90 sensitivity are **not proposed for PAHS**, because:
- 19 of the 25 outputs have too few Severe labels for a stable threshold;
- cross-fitted sensitivity reached only about 0.85 (E2 0.852, E1 0.836), not 0.90;
- false alarms rose to about 3.5 per study (E2 3.53, E1 3.97), from about 1 at the top grade.

**What was known when this was recorded:** S6 had not been submitted or scored. The analyses above were known. The "Moderate or worse" analysis the PI asked for in the same message had not been run.
