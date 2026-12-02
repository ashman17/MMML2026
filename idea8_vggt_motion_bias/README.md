# Why VGGT + RAFT shrinks horizontal motion in MOVi

**VGGT's estimated horizontal focal length accounts for most of the median compression.** In the 19 static-camera scenes, VGGT estimated a focal length above the simulator value in all 38 views, with a median factor of **2.05×**. V2 lifts horizontal coordinates as `X = (u − cx) Z / fx`, so this narrows the rays and reduces horizontal displacement even after aligning the length scale. Replacing K in the v2 lift while retaining its depth, sampled pixels, pose, and original scale changed the median magnitude ratio from **0.53× to 0.99×** across all 36 audit movers, and from **0.49× to 0.99×** across the 13 static-camera movers. All seven reversed signs remained, and normalized absolute error rose from 0.68 to 0.84 across the 36 movers. Correcting a population magnitude bias can amplify individual depth and matching errors. [Diagnostic summary](results/diagnosis_summary.json) · [Per-pair audit](results/diagnosis_rows.csv)

Changing only the horizontal focal term, with the principal point and vertical rays fixed, gave the same **0.99×** median on the static movers. It overshot to **1.11×** across all movers. In moving cameras the rotation mixes axes, and the fixed estimated pose originally used the old rays. [Horizontal-focal-only swap](results/focal_attribution.json)

The focal bias also persisted when VGGT received each image alone or received two copies of that image. On the same 38 static-camera images the median focal ratios were 2.054× joint, 2.053× single-image, and 2.056× duplicated-image. This places the effect outside the distinct-view depth compromise tested here. The unprojection uses VGGT's published field-of-view conversion and the simulator focal convention was verified by reprojection. [Focal input-mode comparison](results/focal_modes.json) · [VGGT intrinsics conversion](https://github.com/facebookresearch/vggt/blob/main/vggt/utils/pose_enc.py)

The instrumented rerun reproduced all 48 archived scene decisions, with 46/48 image and 29/48 scene answers correct. It reproduced 14/36 false-stills and seven wrong signs. The archived rate of 9/12 measures still recall. Still precision was 9/23. The median absolute difference between archived and rerun horizontal predictions was 0.000068 canonical units. The largest was 0.0373. [Rerun batches](runs/diagnosis/) · [Idea 7 audit](../idea7_displacement_audit/README.md)

## Three controlled comparisons

| Mechanism | Static-camera result | Interpretation |
|---|---|---|
| Joint VGGT depth | On 10 movers with localized targets, pose, K, pixels, and the background gauge procedure were fixed. The median magnitude ratio moved from 0.654× joint to 0.681× single-view, closing 8% of the gap. Normalized absolute error rose from 0.760 to 0.827. The paired 95% interval for improvement was [−0.274, +0.090]. The two-slot self-pair yielded 0.687×. | This depth intervention missed the 50% gate. Across the 32 supported movers in both camera regimes, it closed about 11% of the depth comparison's gap and reduced normalized error by 2%. |
| Rotation and surface pooling | On nine localized, high-turn static movers with visible material support, subtracting the oracle rigid-surface offset from v2 increased normalized error from 0.805 to 0.957. Only one localized low-turn static mover supplied that control. | Rotation changes individual surface trajectories. The correction did not explain the systematic shrinkage. The silhouette fallback also changes surface support independently across views. |
| RAFT contamination and correspondence | Only three localized static movers used RAFT with sufficient reprojectable support. Exact rigid correspondences improved normalized absolute error by 7% at verified depth and preserved all three signs. Filtering wrong-instance pixels alone had less than a 1% effect in this subset. | The RAFT comparison is small. It cannot establish population impact in hard scenes where matching or target identity fails. Two static reversals occurred in the silhouette fallback and bypassed RAFT foreground correspondences. |

A stronger depth control replaced the depth samples with simulator measurements at the same localized target pixels, keeping v2's focal lengths. In the ten supported static movers this fixed both sign errors and cut normalized absolute error by 40%, while the median magnitude ratio went **from 0.654× to 0.562×**. With verified depth held fixed, changing only K moved the magnitude ratio **from 0.562× to 1.060×**. This separates focal-driven shrinkage from the local depth errors that turn a small displacement into an estimate with the opposite sign. [Counterfactual definitions](METHODS.md) · [All subgroup results](results/diagnosis_summary.json)

### Four static-camera sign reversals

Displacements below use simulator units. The depth swap keeps predicted K and the exact target-supported endpoint samples.

| Case | Verified center Δx | Aligned v2 Δx | Verified surface depth, predicted K | Diagnosis |
|---|---:|---:|---:|---|
| D-286 | +0.327 | −0.0004 | — | Nearly all lift samples on both views hit another instance. Minimum mask IoU was zero. |
| D-350 | −0.246 | +0.494 | −0.131 | Silhouette fallback. All selected pixels hit the target. Background-aligned view-1 target depth was 1.66× true depth, versus 0.98× in view 2. Verified surface depth with verified K gave −0.254. |
| D-608 | −0.151 | +0.003 | — | Both lift supports were entirely on another instance despite partial mask overlap with the named target. This is an instance-selection failure within the RAFT branch. |
| D-981 | −0.367 | +0.054 | −0.021 | Silhouette fallback. Rigid material motion gave −0.315, while independently pooled verified surfaces with verified K gave −0.045. Changing visible surface support shrank the estimate and depth errors reversed it. |

D-350 illustrates why a large rotation angle alone is insufficient for attribution. Its hypothetical rigid front patch moved about −0.002, but the actual silhouette supports moved −0.254 with verified depth and K. The sign error came from the actual lift's estimated depth. D-981 illustrates a separate pathway where independent surface selection itself suppresses true center motion. Single-view depths retained the wrong signs on both cases. [Per-pair values](results/diagnosis_rows.csv)

Both targets lie left of the principal point. A leftward ray shift contributes a negative displacement, while a drop in estimated depth moves the lifted point towards horizontal zero and contributes a positive displacement. In D-350 these terms were −0.344 and +0.700 canonical units, yielding the erroneous +0.356. In D-981 they were −0.230 and +0.268, yielding +0.039. The decomposition uses each pooled endpoint's effective ray `X/Z` and follows from `ΔX = mean(Z) Δ(X/Z) + mean(X/Z) ΔZ`. [Recorded endpoints](runs/diagnosis/)

## Frozen correction test on 48 fresh MOVi scenes

The holdout contains 36 movers and 12 horizontal stills, with 18 static-camera and 30 moving-camera pairs. The frozen extent estimator was the primary exploratory arm because none of H1–H3 met its advancement threshold. The focal fit used 12 separate static MOVi-D scenes from shards 5–7, giving a factor of **0.4586** applied to the shared predicted focal. Camera metadata supplied that one training target. All holdout interventions consumed predicted evidence, without holdout camera metadata or ground-truth scale, centers, or masks. [Selection and gates](PLAN.md) · [Calibration fit](results/focal_calibration.json) · [Holdout lock](results/validation_lock.json) · [Cohort checks](results/provenance.json)

| Arm | Scene correct | Pair correct | False still / movers | Correct still / 12 | Still precision | False-still rescues | New wrong signs | Passed gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| V2 | 23/48 | 23/48 | 19/36 | 7/12 | 7/26 | — | — | — |
| Single-view depth | 25/48 | 25/48 | 18/36 | 8/12 | 8/26 | 1 | 0 | No |
| Extent-aware center | 30/48 | 29/48 | 14/36 | 9/12 | 9/23 | 7 | 3 | No |
| Stricter flow core | 25/48 | 25/48 | 17/36 | 7/12 | 7/24 | 2 | 0 | No |
| Fixed-depth rescue | **26/48** | **25/48** | **16/36** | **7/12** | **7/23** | **3** | **0** | **Yes, exploratory** |
| Shared focal length | 23/48 | 23/48 | 19/36 | 7/12 | 7/26 | 0 | 1 | No |
| Calibrated focal length | 24/48 | 24/48 | 18/36 | 7/12 | 7/25 | 1 | 1 | No |
| Gated focal correction | 24/48 | 24/48 | 18/36 | 7/12 | 7/25 | 1 | 0 | No |

All eight arms scored 40/48 on image motion. Pair correctness requires both image and scene answers. The fixed-depth rescue recovered E-486, E-638 and E-768, all with moving cameras. It lost zero correct scene calls, retained the exact seven baseline-correct stills, and reduced total wrong signs from nine to seven. With three paired gains and zero losses, the two-sided exact paired p-value is 0.25. The result meets the prespecified numerical gate as a secondary exploratory arm and leaves the static-camera sign question open.

The extent-aware center gave the best scene score and improved both still metrics, but failed the strict sign criterion. Its new wrong signs were D-581, D-947, and E-946. The gated focal correction recovered only D-659, and the ungated correction additionally introduced the D-581 wrong sign. The static stratum moved from 9/18 to 10/18 for either focal arm, and the sign guard retained three total static wrong signs. Both focal arms were below the minimum of three rescues. Focal calibration corrects a systematic geometric factor, but residual localization and endpoint depth errors determine which individual cases cross the deadband. [Holdout per-pair scores](results/holdout_rows.csv) · [Paired transitions and strata](results/holdout_summary.json)

On the original audit the fixed-depth rescue recovered three false-stills but reduced still recall from 9/12 to 8/12. The extent estimator improved still recall to 11/12 and recovered five false-stills, with one newly wrong sign. This exploratory replay supports the same tradeoff between a larger number of mover rescues and sign reliability. [Audit correction replay](results/diagnosis_corrections_summary.json)

![Signed static-camera displacements and fresh holdout correction outcomes](results/motion_bias.png)

## Compute and artifacts

The successful Modal calls reported **783.4 worker seconds** across smoke, diagnosis, focal fit, holdout and focal input-mode comparison. Published L40S, CPU, and memory rates put those successful worker seconds at approximately **$0.52**, before startup, idle time, and the initial smoke startup failure. The first smoke attempt failed during import and was stopped. A corrected four-pair smoke completed before the full diagnosis. These are worker-time estimates from run logs. [Modal pricing](https://modal.com/pricing) · [Smoke](https://modal.com/apps/zhengfel/main/ap-ckpgboGmqqIegEzi1OqXLs) · [Diagnosis](https://modal.com/apps/zhengfel/main/ap-jshLdzhNxj83zGYe31rGhK) · [Focal fit](https://modal.com/apps/zhengfel/main/ap-aKFfFsFyQuFyrDB42o1SkJ) · [Holdout](https://modal.com/apps/zhengfel/main/ap-z3jxeg51T7bL8dfap9hhZZ) · [Focal modes](https://modal.com/apps/zhengfel/main/ap-wNe73F85p4ALru9A2bTZRP)

All new code and outputs are in this folder. The archived Idea 7 sources were read-only dependencies and their frozen hashes were verified. The runs used public MOVi data. `MMSI_Bench.parquet` was untouched. [Reproduction commands and coordinate conventions](METHODS.md)
