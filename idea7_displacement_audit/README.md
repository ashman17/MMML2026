# Two-view grounding understates horizontal motion on fresh MOVi scenes

**Keep the 0.05 scene deadband and prioritize how the grounder lifts a named object's center.** The pilot failure recurred: v2 called **14/36 moving targets still (38.9%)** on 48 fresh scenes, compared with **5/16 (31.3%)** on the 24-pair pilot. After independently matching the grounder's depth scale to simulator units, the predicted displacement was smaller in absolute value on **31/36** fresh movers. The median predicted magnitude was **0.53 times** the verified magnitude. This tendency held for both directions (16/18 left, 15/18 right), and for 28/33 movers whose two predicted image endpoints were each within 0.075 of the simulator center.

A fixed 0.02 scene threshold recovered seven correct directions, but lost three previously correct true-still cases. One more mover changed from still to the wrong direction. Geometry contributes alongside the threshold: seven fresh movers had reversed signs, including four under a static camera. The oracle results favor an object-center follow-up, with camera alignment implicated in particular moving-camera cases. The estimates describe a deliberately motion-balanced, visibility-filtered MOVi cohort. The two cohorts have different designs, so the difference in their rates does not establish a deterioration.

## Fresh results

Pair accuracy requires both the image and scene answer to be correct for the same target. Still precision uses all predicted scene-still calls as its denominator. Still recall uses the 12 verified scene-still cases.

| Evidence or readout | Pair | Image | Scene | Still precision | Still recall | False-still / moving |
|---|---:|---:|---:|---:|---:|---:|
| Verified centers and pose | 48/48 | 48/48 | 48/48 | 12/12 | 12/12 | 0/36 |
| Frozen v2 | 29/48 | 46/48 | 29/48 | 9/23 | 9/12 | 14/36 |
| Frozen v2b, flow–mask gate | 29/48 | 46/48 | 29/48 | 9/23 | 9/12 | 14/36 |
| V2, no surface flow | 27/48 | 46/48 | 27/48 | 8/22 | 8/12 | 14/36 |
| V2, raw VGGT pose | 28/48 | 46/48 | 28/48 | 9/24 | 9/12 | 15/36 |
| Locked v2 threshold, 0.02 | 32/48 | 46/48 | 33/48 | 6/12 | 6/12 | 6/36 |

**Scene confusion matrices.** Entries within each cell give predicted left / right / still counts for the indicated truth. Row sums are 18 left, 18 right and 12 still.

| Truth | Verified | V2 | V2b | No surface flow | Raw pose | Threshold 0.02 |
|---|---|---|---|---|---|---|
| Left | 18 / 0 / 0 | 8 / 2 / 8 | 8 / 2 / 8 | 8 / 3 / 7 | 7 / 2 / 9 | 11 / 3 / 4 |
| Right | 0 / 18 / 0 | 0 / 12 / 6 | 0 / 12 / 6 | 0 / 11 / 7 | 0 / 12 / 6 | 0 / 16 / 2 |
| Still | 0 / 0 / 12 | 1 / 2 / 9 | 1 / 2 / 9 | 3 / 1 / 8 | 1 / 2 / 9 | 3 / 3 / 6 |

### Where the false-still calls occur

Of 36 fresh movers, **20** had the correct sign and exceeded the deployed deadband, **9** had the correct sign inside it, **7** had the wrong sign and **0** rounded to zero at five decimals. Five of the seven wrong-sign estimates fell inside the deadband, accounting for the remainder of the 14 false-stills. V2b produced identical evidence for all 48 pairs. In the pilot the corresponding v2 counts were 9, 4, 3 and 0 out of 16 movers. V2b's were 10, 4, 2 and 0.

| Fresh v2 stratum | All pairs | Image correct | Scene correct | Pair correct | False-still / movers | Wrong sign / movers |
|---|---:|---:|---:|---:|---:|---:|
| Verified horizontal still | 12 | 12/12 | 9/12 | 9/12 | — | — |
| Small, 0.05 < ∣Δx∣ ≤ 0.20 | 12 | 11/12 | 3/12 | 3/12 | 8/12 | 2/12 |
| Moderate, 0.20 < ∣Δx∣ ≤ 0.50 | 12 | 11/12 | 6/12 | 6/12 | 5/12 | 5/12 |
| Large, ∣Δx∣ > 0.50 | 12 | 12/12 | 11/12 | 11/12 | 1/12 | 0/12 |
| Static camera | 19 | 18/19 | 12/19 | 12/19 | 4/13 | 4/13 |
| Moving camera | 29 | 28/29 | 17/29 | 17/29 | 10/23 | 3/23 |
| Target turns <15° | 16 | 16/16 | 10/16 | 10/16 | 6/12 | 2/12 |
| Target turns ≥15° | 32 | 30/32 | 19/32 | 19/32 | 8/24 | 5/24 |
| Flow-matched surface | 33 | 31/33 | 18/33 | 18/33 | 11/21 | 3/21 |
| Silhouette fallback | 15 | 15/15 | 11/15 | 11/15 | 3/15 | 4/15 |

Motion size showed the clearest gradient. Higher-rotation targets had a lower observed false-still rate (8/24 vs 6/12), and both camera regimes contained errors. These small, overlapping groups cannot isolate rotation or camera effects. Flow availability also selects for particular scenes. The within-pair ablation gives a cleaner comparison of grounder behavior. [Counts and denominators for every arm and stratum](results/strata.csv)

### The deployable threshold test

The only candidate changed the fixed scene threshold from 0.05 to 0.02 canonical units. It used no scale oracle. On development it correctly recovered three movers, changed one to wrong-direction motion and lost two true-stills. The threshold, cohort and grounder source hashes were locked before external inference.

On fresh scenes it removed **8/14** baseline false-still calls. **7/8** became correct motion. The other, `movi-d-981`, went right although the target moved left. Six recoveries were also pair wins. The seventh, `movi-e-95`, retained an incorrect image answer. The candidate turned **3/9** baseline-correct true-stills into motion and reduced still recall from **9/12 to 6/12**. The net pair gain of three fails the locked preservation criterion.

| Alternative compared with fresh v2 | Pair wins | Pair losses | Both correct | Both wrong |
|---|---:|---:|---:|---:|
| V2b | 0 | 0 | 29 | 19 |
| No surface flow | 5 | 7 | 22 | 14 |
| Raw VGGT pose | 0 | 1 | 28 | 19 |
| Threshold 0.02 | 6 | 3 | 26 | 13 |

The threshold won on D-71 and E-301, 523, 527, 952, 991. It lost on D-545 and E-244, 453. Removing surface flow won on D-868, 899 and E-118, 527, 952. It lost on D-522, 545 and E-244, 427, 456, 571, 764. Raw pose lost E-744. The flow ablation had the same total false-still count as v2 while introducing five new ones. [Every paired comparison and transition ID](results/paired_changes.json)

## What scale alignment explains

The deployed threshold uses canonical model units. For the following measurements we mapped those units to simulator length using the simulator's first-view median **axial** depth divided by the grounder's canonical median of 5. This positive factor rescales the two predicted endpoints and camera translation together. It uses no target displacement, applies to static cameras and is available only offline. The fresh per-scene factors ranged from 0.555 to 2.281. Predicted points still describe visible surfaces, while simulator truth describes centers of mass. [Derivation, coordinate convention and assumptions](METHODS.md)

![Predicted versus verified fixed-frame displacement for the pilot and the fresh cohort, with full-range and zoomed panels.](results/displacement.png)

The dashed line is exact equality. The vertical and horizontal bands mark ±0.05 simulator units. Orange identifies a false-still under the original deployed canonical threshold, so an orange point may lie outside the horizontal band after oracle scaling. The median absolute ratio was 0.59 for the 16 pilot movers and 0.53 for the 36 fresh movers. Even within the 13 fresh static-camera movers, 10 estimates had smaller magnitude than truth. Among the 14 fresh false-stills, the median ratio was 0.27.

| Offline scene readout | All fresh correct | Moving correct | True-still correct | Correct among original 14 false-stills |
|---|---:|---:|---:|---:|
| Deployed v2 | 29/48 | 20/36 | 9/12 | 0/14 |
| Scale-aligned predicted points and pose | 35/48 | 27/36 | 8/12 | 7/14 |
| Aligned predicted points with verified pose | 34/48 | 27/36 | 7/12 | 8/14 |
| Verified centers with aligned predicted pose | 46/48 | 35/36 | 11/12 | 13/14 |
| Verified centers and pose | 48/48 | 36/36 | 12/12 | 14/14 |

Scale alignment recovered seven of the original 14. Six still fell inside the metric deadband and D-981 crossed it with the wrong sign. The seven unresolved cases distinguish several mechanisms. Columns below are scene predictions in simulator units after the named substitution.

| Fresh ID | Truth | Scale alone | Verified pose | Verified centers |
|---|---|---|---|---|
| movi-d-286 | right | still | still | right |
| movi-d-608 | left | still | still | left |
| movi-d-981 | left | right | right | left |
| movi-e-118 | right | still | right | right |
| movi-e-549 | left | still | left | right |
| movi-e-582 | left | still | still | left |
| movi-e-965 | left | still | still | left |

Verified centers recovered **6/7** unresolved cases, verified pose **2/7**, with E-118 in both groups. The static-camera D-981 sign reversal (verified −0.368, aligned prediction +0.054) survives the true pose. A scalar multiplier cannot fix it. E-549 is the converse example: the target moves left, true pose recovers left, and true centers with predicted pose give right. Its true camera turn was 20.0° and estimated rotation error 4.73°. E-952 was correct after scale alignment and became still when the pose was replaced, illustrating error cancellation.

Two original false-stills, D-286 and E-118, had maximum normalized image endpoint errors of 0.551 and 0.266. A center swap also repairs potential localization errors on those pairs. The diagnostic therefore favors investigating target identity, surface selection and center lifting together. E-549 warrants a separate alignment check. The swaps cannot uniquely apportion blame among identity, intrinsics, depth, pose and their interactions. [Per-case coordinates, endpoint errors, lift source and oracle swaps](results/per_pair.csv) · [Oracle totals](results/oracle_summary.csv)

## Reproduction of the earlier 24 pairs

The unchanged deterministic reader recovered 24/24 verified pairs. Under saved predictions it matched the archived clamped Qwen answer in both frames on every pair for both grounders (48/48 answers per variant). The variants shared exactly the same five false-still IDs. V2b's sole pair win was E-889, which repaired a direction reversal. No new reader inference was needed.

| Pilot arm | Pair | Image | Scene | Still precision | Still recall | False-still / movers |
|---|---:|---:|---:|---:|---:|---:|
| V2 | 17/24 | 24/24 | 17/24 | 8/13 | 8/8 | 5/16 |
| V2b | 18/24 | 24/24 | 18/24 | 8/13 | 8/8 | 5/16 |
| No surface flow | 13/24 | 24/24 | 13/24 | 4/10 | 4/8 | 6/16 |
| Raw VGGT pose | 17/24 | 24/24 | 17/24 | 8/13 | 8/8 | 5/16 |
| Threshold 0.02 | 18/24 | 24/24 | 18/24 | 6/7 | 6/8 | 1/16 |

The pilot v2 confusion rows (predicted left / right / still) were **3 / 1 / 4** for true left, **1 / 6 / 1** for true right and **0 / 0 / 8** for true still. V2b's true-right row was **0 / 7 / 1**. All other cells were identical. [Full pilot and fresh confusion matrices](results/summary.json)

| Shared false-still ID | Verified Δx, sim | Predicted Δx, canonical | Sign | Inside 0.05 by | Camera shift, sim | Camera turn | Target turn | Lift evidence |
|---|---:|---:|---|---:|---:|---:|---:|---|
| movi-e-190 | +0.23044 | +0.00742 | same | 0.04258 | 0.829 | 2.32° | 29.42° | flow inferred |
| movi-e-215 | −0.15460 | +0.04190 | opposite | 0.00810 | 2.648 | 72.70° | 18.21° | unavailable |
| movi-e-396 | −0.14135 | −0.02443 | same | 0.02557 | 1.290 | 21.74° | 100.68° | unavailable |
| movi-e-663 | −0.73575 | −0.02364 | same | 0.02636 | 0.206 | 0.80° | 72.84° | unavailable |
| movi-e-878 | −0.12801 | −0.04198 | same | 0.00802 | 0.189 | 1.35° | 1.34° | flow inferred |

The earlier description of exclusively modest, rotating-target errors misses E-663's large displacement and E-878's 1.34° endpoint turn. The historic transfer exporter dropped lift diagnostics. Changed endpoints relative to the no-flow arm establish flow use on E-190 and E-878. Equal endpoints on the other three leave the branch unverified. The fresh exporter retained the branch for every prediction. Offline scale alone correctly recovered 1/5 pilot false-stills. Verified centers plus aligned predicted pose recovered 4/5, and aligned surface points plus verified pose recovered 1/5. [All failed pilot pairs, including wrong-direction cases](results/pilot_failures.csv)

## Compute and reproducibility

The fresh run used one L40S at a time for two batches of 24. Worker times were 130.72 s and 124.54 s, totaling **255.26 s (4.25 minutes)**. The grounder used Qwen only for its existing localization and verification calls. The saved two-image predictions support all four frozen arms and the threshold candidate. The 48-scene selection and candidate were frozen before GPU inference, and 72 checksum-verified public records supplied independent oracle depths for scoring. Both earlier pilots were excluded and MMSI-Bench remained held out. [Modal run](https://modal.com/apps/zhengfel/main/ap-0QDtt3dlKkybzk71qYFLgz) · [Cohort manifest](fresh/pairs.jsonl) · [Raw prediction batches](predictions/) · [Exact reproduction commands](METHODS.md#reproduction)
