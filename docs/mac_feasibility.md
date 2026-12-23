# Mac feasibility check: does the frozen pipeline run on a 16 GB Apple M4?

Part of the feasibility check in `protocol_v6_decisions.md` (23 Dec 2026). It asks whether the frozen pipeline runs reliably on this Mac (Apple M4, 16 GB) and gives the grades it gave on Kaggle. It says nothing about accuracy.

## First test (23 Dec 2026, accepted by the PI)

Three random validation studies (97634230, 777619397, 1995123254; seed 42), DICOM to E1 and E2 grades, on MPS and on CPU. All six runs finished. Against Phase 1: 0 of 75 grades changed for E1 and for E2, largest centre shift 0.012 mm. Time per study 2.3–3.0 min on MPS and 2.9–4.3 min on CPU. Peak memory 8.8–9.7 GB on MPS and 12.4–12.6 GB on CPU, with 1.4–2.6 GB free at the lowest point, and swapping in five of the six runs.

## Rules for the 20-study check (PI, 23 Dec 2026; committed before any of these studies was run)

**Studies.** 20 validation studies drawn at random without the three above: `random.Random(43).sample(pool, 20)`, where `pool` is the 293 remaining validation IDs in ascending order. Run in the order drawn:

180341550, 2061180096, 1013791258, 3515641631, 2689024656, 624472591, 3477102602, 3760831283, 75336136, 3892114403, 3218815255, 2692415380, 4077504252, 3240785276, 2851578449, 1302048123, 308645397, 707927308, 838134337, 2728250599

**How.** On MPS, one study at a time, nothing else running, after a restart of the Mac. The steps are the frozen ones (segmentation, nnU-Net crops, level stacks, Stage 2 with all six models). The frozen scripts are unchanged; Stage 2 goes through `scripts/predict_hidden_device.py`, which changes only the device line.

**Pass rule. All three must hold:**
1. **All 20 studies finish** on MPS without a crash or running out of memory.
2. **The median time is at most 10 minutes** per study, from DICOM to grades.
3. **From the saved Kaggle crops, E1 and E2 give the same top grades as the reference:** no change in any of the 500 outputs (20 studies × 25), for E1 and for E2.

**Reported, not part of the pass rule:** full-pipeline grade changes and centre shifts against Phase 1, peak memory, swap and disk use.

**If MPS fails on a study,** it is recorded as a failure. The study is then rerun on CPU and both results are reported. A successful CPU rerun does not undo the failure.

**Two larger scans, run separately on MPS after the 20 and not part of the pass rule** (same CPU rerun if MPS fails):
- *Largest validation series by voxels:* study **4024872715** (sagittal T2, 836 × 704 × 25, 14.7 million voxels). Study 4101309917 has series of identical size; the lower ID is taken.
- *Longest coverage, head to foot:* study **2504110412** (sagittal T1, 372 mm, 20 slices). Studies 1979480595 and 3664042467 have the same length; this one has the most slices, so it is also the largest after nnU-Net's resampling.

Both were chosen from the geometry of the 592 validation sagittal series alone (headers of the saved Phase 1 segmentations). Neither is among the 20.

**Never used:** labels, any accuracy metric, the test split. After the runs: stop and report.

### Details filled in by Claude (fixed with the rules, for the PI to correct before the run)

- *Finish* means: every step exits normally, both nnU-Net and the later steps produce their output for every sagittal series, and no output is filled with the fallback class frequencies. Any nnU-Net error counts as a failure, **including one that the script recovers from by retrying a series**. So does a step that runs longer than 60 minutes. The Phase 1 run had no segmentation error on any validation series, so any error here comes from this machine.
- *Running out of memory* means an out-of-memory error or macOS killing the process. Swapping alone is not a failure; it is reported.
- *Time* is wall time over the four steps, model loading included and downloads excluded. The median is over all 20 MPS runs.
- *Saved Kaggle crops* are the Phase 1 Task 7 bundles (`kaggle-phase1-task7` v2). They are graded on MPS.
- *Reference* is the frozen validation predictions of the six models with their frozen temperatures, averaged into E1 and E2 (the files that matched exactly in rehearsal rule (a), 22 Dec 2026).
- *MPS fallback* (`PYTORCH_ENABLE_MPS_FALLBACK`) stays off, so an operation MPS does not support fails instead of moving silently to the CPU.
- The run stops early only if free disk space falls below 15 GB, to protect the Mac. That would be reported as an incomplete check, not a pass.
