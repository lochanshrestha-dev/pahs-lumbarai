# Amendment 2 to the cropping plan: hand segmentation of bodies and discs

**Signed by the PI, Dr. Lochan Shrestha, 26 December 2026, before the 10 studies were drawn.** It amends the section "Hand segmentation for the localizer Dice check" in `docs/cropping_analysis_plan.md`. Everything not mentioned here stays as signed.

## Why, and when it was decided

The PI outlined one practice study from the training set. The five vertebral bodies and five discs took 31 min 44 s. He also tried the posterior elements, but could not outline them reliably on that scan.

**This was decided after the practice study, before the 10 studies were drawn and before any Dice was calculated on LumbarDISC.** The practice outline has not been compared with the nnU-Net result.

## What changes

| | Signed plan | This amendment |
|---|---|---|
| Outlined | L1 to L5 with posterior elements, and five discs | **L1 to L5 bodies only**, and five discs |
| Main measure | Vertebrae and discs | **Disc Dice** |
| Secondary measure | None | **Vertebral body Dice** |
| Disc limit | 0.75 | 0.75, unchanged. How it is read is fixed below |
| Vertebra limit | 0.80 | 0.80 was set for whole vertebrae. For bodies it is **a reference value only**, with no pass or fail |
| Time | About 1 hour per study (estimate) | About 32 minutes, from one practice study; about 5.5 hours for 10 |

**Reading the disc limit.** The mean disc Dice, with levels as labelled, is held to 0.75. The 95% interval is shown beside it. If the interval includes 0.75, the report says so.

**Body Dice** is reported for each vertebra, L1 to L5, as well as the mean.

**Outlining the body.** On slices where a pedicle joins the body, the outline stops at the line of the body's rear wall.

**What this check can no longer show.** It does not measure whole-vertebra Dice on LumbarDISC, and the report must say so. The PAHS localizer check and its limits are not changed by this amendment.

**No cleaning.** Stray specks in the PI's outlines are left as they are. No mask is cleaned by hand after Dice has been seen.

## Removing the posterior elements from the nnU-Net masks

The nnU-Net vertebra masks include the posterior elements, so they must be cut before body Dice is calculated.

### The rule

The cut follows the front of the canal **as predicted by the nnU-Net**. It never uses the PI's outlines. It is made in the image's own grid, one pixel row (one height) at a time.

1. Keep the largest connected piece of the predicted canal.
2. At each height, take the three sagittal slices nearest the middle of the canal at that height, or all of them if there are fewer. The cut position is the median of the canal's front edge on those slices.
3. Smooth the positions with a running median over 10 mm of height.
4. **Use the same position at that height on every sagittal slice.** Vertebra voxels in front of it are kept. Voxels at or behind it are removed.
5. Apply the identical cut to the nnU-Net vertebra masks and to the PI's body outlines, then calculate Dice. **Discs are never cut.**

### Where no canal is seen

- **Outer slices, beside the canal.** This is expected in every study. Step 4 covers it: these slices use the cut found in the middle at the same height.
- **A gap in height,** for example where severe stenosis breaks the predicted canal: a straight line between the nearest heights above and below.
- **Above or below the end of the predicted canal:** the nearest cut position is carried on.
- **No canal predicted anywhere in the study:** body Dice cannot be calculated. The study is listed as "no cut possible" and is not replaced. Its disc Dice still counts.

The report gives the number of heights filled in these ways for each study.

### Known weaknesses

- **Pedicle stubs.** The canal's front lies slightly behind the body's rear wall, so short stubs of pedicle stay in the nnU-Net mask. This lowers body Dice a little. The rear wall of the body can lie further forward on the outer slices than in the middle, especially at L5. In the practice outline the outermost slices at L5 were about 4 to 8 mm further forward (median over the height of the body). More pedicle then stays in the nnU-Net mask, which lowers body Dice for that vertebra. At L1 and L2 many outer slices lay about 2 to 4 mm further back, so the cut may trim a little of the body there.
- **A rotated spine.** One position per height is used from left to right, so with rotation the cut can fall too far forward on one side and too far back on the other.
- **Hidden errors.** If the predicted canal lies too far forward, the cut removes real body from both masks, and Dice will not show it. The report therefore gives the percentage of the PI's body outline removed in each study.

## Test on SPIDER first

The rule is tested before any Dice is calculated on LumbarDISC. It uses the T2 volumes (`t2`, not `t2_SPACE`) among the 87 held-out SPIDER volumes, with the nnU-Net predictions already saved from Phase 1. It needs no training and no GPU.

**SPIDER gives the body and posterior elements the same label, so it has no direct answer for every slice.** Near the midline, though, the canal separates them into two pieces, and there the answer is known. A piece in front of the reference canal is body, and a piece behind it is posterior elements. Slices where one piece runs past the canal are left out of tests 1 and 2 and counted.

| Test | What is checked | Pass |
|---|---|---|
| 1. The body is kept | Share of the reference body still there after the cut, per vertebra, on the slices described above | Mean at least 98%, and at least 95% kept in 95% of vertebrae |
| 2. Posterior elements are removed | Share of the reference posterior elements left after the cut, on the same slices | Mean at most 5% |
| 3. The predicted canal is good enough | Body Dice, nnU-Net against reference, with the cut from the predicted canal and again from the reference canal | Means differ by at most 0.01 |
| 4. The outer slices look right | The PI reviews every slice of 10 of these volumes, chosen with `random.Random(45)` from the sorted IDs. The sheets show the image, the SPIDER reference and the cut from the reference canal, with **no nnU-Net result** | The PI accepts the cut on all 10 |

These limits are proposals, set before the rule was run on any data.

**If a test fails: stop and report to the PI.** The rule and the limits are not adjusted to pass, and no body Dice is calculated on LumbarDISC until he decides. The disc Dice does not depend on this test.

The test also gives body Dice on held-out SPIDER T2. This is the fair comparison for the LumbarDISC body Dice. The Phase 1 figure of 0.904 is for whole vertebrae.

## What stays as signed

- 10 validation studies, one sagittal T2 series each, drawn with seed 44 by the signed rule.
- None excluded for being difficult or for a level shift. The replacement rule for unreadable T2 is unchanged.
- The PI outlines from scratch, and no nnU-Net result for these studies is shown to him.
- Mean Dice with 95% intervals, with levels as labelled and again with levels matched.
- One reader, no repeat reading, T2 only. Images and masks stay out of the repository.

## Order of work

1. The PI signs this amendment.
2. Code and synthetic tests for the cut, then the SPIDER test. Drawing and outlining the 10 may start meanwhile, because the outlines do not depend on the cut.
3. Dice on the 10, once all 10 outlines are finished. Body Dice also needs the SPIDER test to have passed.

## Sign-off

Signed by the PI, Dr. Lochan Shrestha, 26 December 2026.

---

*Everything below was added after signing. The signed text above is unchanged.*

Correction, 26 December 2026, agreed by the PI, Dr. Lochan Shrestha. Step 1 of the rule contradicted the text on gaps in height, because keeping only the largest piece leaves no gap to bridge. Step 1 now reads: Keep every connected piece of the predicted canal that spans at least 10 mm of height. If none does, keep the largest piece. This was found while the code was being written, before the cut was run on any real data.
