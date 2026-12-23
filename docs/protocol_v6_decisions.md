# Decisions towards protocol v6

Dated PI decisions, recorded here so that the signed plans stay as signed.

## 23 Dec 2026: intended PAHS grader (PI, Dr. Lochan Shrestha)

**Decision.** The PI intends to propose **E2** (the three ViT-S/16 seeds, each with its frozen temperature, scaled probabilities averaged) as the PAHS grader in protocol v6, with the **single EfficientNet-B4** as a pre-specified comparator, **whatever S6 scores**. It is subject to a feasibility check on PAHS hardware.

**Status.** This is an intention, not an adoption. The signed Objective 7 plan (`objective7_plan.md`) is unchanged, and under it and protocol v5 Section 4.4 the deployable model is still the single EfficientNet-B4.

**What was known when this was recorded** (23 Dec 2026, 03:45 UTC):
- S6 (E3) had been neither submitted nor scored; its notebook was running on the example study.
- S5 (E2) had been scored (private 0.525510, public 0.435575), as had S1–S4, and the Objective 7 validation comparison was complete. The intention was therefore formed with those results known.
- The Severe and L4–L5 canal operating characteristics of the B4 and ViT seeds, E1 and E2 on validation, which the PI asked for in the same message, had not yet been reported for this decision.
