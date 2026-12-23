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

### "Moderate or worse" at the top grade as the flag, E1 and E2, validation (added 23 Dec 2026, after the third note was committed at 574bfee)

Report only; nothing is frozen. A label is flagged when the ensemble's top grade is Moderate or Severe. Same inputs as above (7,286 labels: 5,659 Normal/Mild, 1,189 Moderate, 438 Severe); the test split was not read. PPV is the share of flagged labels that are truly Moderate or Severe. False flags are flagged Normal/Mild labels, per study over all 296 studies. 95% CI from the paired study bootstrap (2,000 resamples). Script: `scripts/moderate_or_worse_o7.py`; tables in `outputs/protocol_v6_severe_val/moderate_or_worse/`.

**Overall**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.904 (0.874 to 0.931) | 0.952 (0.929 to 0.971) | +0.048 (+0.021 to +0.076) |
| Moderate flagged | 0.652 (0.617 to 0.684) | 0.719 (0.686 to 0.755) | +0.067 (+0.041 to +0.095) |
| Specificity on Normal/Mild | 0.879 (0.866 to 0.892) | 0.880 (0.865 to 0.892) | +0.001 (−0.008 to +0.009) |
| PPV | 0.631 (0.601 to 0.659) | 0.651 (0.623 to 0.678) | +0.021 (+0.005 to +0.038) |
| False flags per study | 2.32 (2.09 to 2.54) | 2.30 (2.06 to 2.56) | −0.02 (−0.18 to +0.14) |
| Severe called Normal/Mild | 0.096 (0.069 to 0.126) | 0.048 (0.029 to 0.071) | −0.048 (−0.076 to −0.021) |

**Spinal canal**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.871 (0.771 to 0.952) | 0.968 (0.919 to 1.000) | +0.097 (0.000 to +0.203) |
| Moderate flagged | 0.683 (0.590 to 0.767) | 0.808 (0.731 to 0.878) | +0.125 (+0.037 to +0.213) |
| Specificity on Normal/Mild | 0.959 (0.947 to 0.970) | 0.954 (0.942 to 0.966) | −0.005 (−0.015 to +0.006) |
| PPV | 0.698 (0.627 to 0.765) | 0.706 (0.642 to 0.764) | +0.008 (−0.049 to +0.065) |
| False flags per study | 0.18 (0.14 to 0.23) | 0.20 (0.15 to 0.26) | +0.02 (−0.03 to +0.07) |
| Severe called Normal/Mild | 0.129 (0.048 to 0.229) | 0.032 (0.000 to 0.081) | −0.097 (−0.203 to 0.000) |

**Left foramen**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.964 (0.909 to 1.000) | 0.929 (0.855 to 0.984) | −0.036 (−0.089 to 0.000) |
| Moderate flagged | 0.616 (0.544 to 0.681) | 0.682 (0.622 to 0.745) | +0.067 (+0.009 to +0.126) |
| Specificity on Normal/Mild | 0.876 (0.856 to 0.896) | 0.887 (0.866 to 0.908) | +0.011 (−0.006 to +0.029) |
| PPV | 0.594 (0.538 to 0.652) | 0.633 (0.578 to 0.693) | +0.039 (0.000 to +0.080) |
| False flags per study | 0.49 (0.41 to 0.57) | 0.44 (0.36 to 0.52) | −0.04 (−0.11 to +0.02) |
| Severe called Normal/Mild | 0.036 (0.000 to 0.091) | 0.071 (0.016 to 0.145) | +0.036 (0.000 to +0.089) |

**Right foramen**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.917 (0.843 to 0.981) | 0.917 (0.845 to 0.981) | 0.000 (−0.065 to +0.068) |
| Moderate flagged | 0.637 (0.574 to 0.703) | 0.611 (0.546 to 0.678) | −0.027 (−0.082 to +0.027) |
| Specificity on Normal/Mild | 0.884 (0.862 to 0.904) | 0.915 (0.896 to 0.933) | +0.031 (+0.012 to +0.050) |
| PPV | 0.625 (0.570 to 0.680) | 0.689 (0.627 to 0.746) | +0.064 (+0.017 to +0.110) |
| False flags per study | 0.45 (0.37 to 0.53) | 0.33 (0.26 to 0.40) | −0.12 (−0.20 to −0.04) |
| Severe called Normal/Mild | 0.083 (0.019 to 0.157) | 0.083 (0.019 to 0.155) | 0.000 (−0.068 to +0.065) |

**Left subarticular**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.898 (0.843 to 0.944) | 0.953 (0.905 to 0.991) | +0.055 (0.000 to +0.108) |
| Moderate flagged | 0.699 (0.641 to 0.758) | 0.784 (0.734 to 0.835) | +0.086 (+0.034 to +0.138) |
| Specificity on Normal/Mild | 0.820 (0.795 to 0.845) | 0.804 (0.776 to 0.831) | −0.016 (−0.038 to +0.005) |
| PPV | 0.618 (0.571 to 0.663) | 0.619 (0.574 to 0.663) | +0.002 (−0.027 to +0.029) |
| False flags per study | 0.63 (0.54 to 0.72) | 0.69 (0.59 to 0.79) | +0.06 (−0.02 to +0.13) |
| Severe called Normal/Mild | 0.102 (0.056 to 0.157) | 0.047 (0.009 to 0.095) | −0.055 (−0.108 to 0.000) |

**Right subarticular**

| | E1 | E2 | E2 − E1 |
|---|---|---|---|
| Severe flagged | 0.895 (0.841 to 0.944) | 0.970 (0.938 to 0.993) | +0.075 (+0.034 to +0.123) |
| Moderate flagged | 0.642 (0.585 to 0.700) | 0.756 (0.703 to 0.807) | +0.114 (+0.065 to +0.163) |
| Specificity on Normal/Mild | 0.833 (0.803 to 0.859) | 0.812 (0.779 to 0.840) | −0.021 (−0.043 to 0.000) |
| PPV | 0.649 (0.597 to 0.701) | 0.653 (0.606 to 0.698) | +0.003 (−0.025 to +0.032) |
| False flags per study | 0.57 (0.48 to 0.67) | 0.64 (0.54 to 0.75) | +0.07 (+0.00 to +0.14) |
| Severe called Normal/Mild | 0.105 (0.056 to 0.159) | 0.030 (0.007 to 0.062) | −0.075 (−0.123 to −0.034) |

Severe labels called Normal/Mild: 42 of 438 with E1 and 21 with E2, a difference of −21 (95% CI −34 to −9). By condition (E1 / E2): canal 8 / 2, left foramen 2 / 4, right foramen 5 / 5, left subarticular 13 / 6, right subarticular 14 / 4. The conditions were not adjusted for multiple comparisons, and the counts are small.
