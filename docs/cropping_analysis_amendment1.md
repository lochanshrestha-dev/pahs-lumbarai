# Amendment 1 to the cropping plan: arm 1S

**Signed by the PI, Dr. Lochan Shrestha, 23 December 2026, before arm 1S was built.** It amends `docs/cropping_analysis_plan.md`. Everything not mentioned here stays as signed.

## Why, and when it was written

This amendment was prompted by the slice mismatch found in Task 1. On validation, arm 1 has the same centre slice as arm 3 in:
- **Axial:** 154 of 1,340 stacks (11%).
- **Sagittal:** 45% of left T1, 45% of right T1 and 49% of midline T2 stacks.

So arm 3 − arm 1 mixes the crop with slice choice, and arm 3L does not separate them.

**It was written before any training in this analysis, with no scores seen for arms 1, 2, 3L or 1S.** The inputs for arms 1, 2 and 3L had been built and their sheets reviewed. The scores of arms 3 and 4 and of LumbarNet-25 were already known, on validation and on test, as the plan says.

## Arm 1S: whole images at arm 3's slices

| | |
|---|---|
| In-plane view | whole image, padded to a square and reduced to 128 pixels, exactly as arm 1 |
| Slices | exactly arm 3's: same series and same five slices for every stack |
| Pixel size | the same as arm 3L's for every stack |
| Missing stacks | exactly arm 3's |
| Runs | 3 new: seeds 42 / 43 / 44, same settings as every other arm |

Arm 1S is not free of localization: its slices come from the patient's own disc, found by the nnU-Net.

## Status

**Secondary and exploratory**, validation only, unadjusted. The test set and the RSNA hidden test stay closed. Arm 3 − arm 1 stays the main comparison, and its reading rules and the share of the gain are unchanged.

## Comparisons added

| Comparison | What differs |
|---|---|
| Arm 1S − arm 1 | Slice choice only, including which stacks are missing |
| Arm 3 − arm 1S | The crop and its finer detail, at the same slices |
| Arm 3L − arm 1S | The crop, at the same slices and the same pixel size |

The analysis is the plan's: macro QWK, seed means, 2,000 paired bootstrap resamples of studies, seed 42. Each comparison is read with the plan's 0.04 margin and interval rules, the same five readings as its table for arm 3 − arm 1.

The parts need not add up neatly, because the effects of slices, crop and detail may depend on each other.

## Changed rule: "cropping helps beyond added detail"

The signed plan says:

> "Cropping helps beyond added detail" is claimed only if 3L − 1 also has a gain of at least 0.04 with its interval above zero. Even then the gain includes slice choice, because 3L − 1 removes the detail difference but not the slice-choice difference.

It is replaced by:

> "Cropping helps beyond added detail" is claimed only if **3L − 1S** also has a gain of at least 0.04 with its interval above zero. 3L and 1S use the same slices and the same pixel size, so this gain includes neither detail nor slice choice.

3L − 1 is still reported, but no longer decides this claim.

## Checks before any smoke run or training

1. **Automatic check.** Every arm 1S stack has the same series and the same five slices as arm 3, and the same stacks are missing, in train and validation. Tolerance: zero. The build also checks that no test study is touched and that arm 1S has arm 3L's pixel size for every stack. If any check fails: stop and report to the PI.
2. **PI review of 5 sheets.** The five lowest study IDs among the 20 validation studies already reviewed: 259346069, 276432797, 395898502, 777619397 and 1713964051. Each sheet shows arm 1S beside arms 1, 3 and 3L.

**No smoke run and no training, for any arm, until arm 1S is built, the automatic checks pass and the PI has passed the 5 sheets.** The signed smoke run, with its zero tolerance, then comes before all training.

## Cost

2.5 to 4 more T4-hours expected, 6 at most. The whole analysis becomes about 10.5 to 17, 24 at most.

## Sign-off

Signed by the PI, Dr. Lochan Shrestha, 23 December 2026.
