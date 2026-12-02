# Idea 2 results index (Zhengfei, as of 2026-12-02)

This is a map of the Idea 2 experiments for the final presentation and report. Every folder has its own report, which records the method, the pre-registration and the numbers. This page lists each folder's question and its headline result.

**What is in git and what is not.**
- **In git:** code, plans, reports, small result JSON/JSONL/CSV and figures.
- **Local disk only:** model weights and caches (`*.pkl`, `*.npz`, `*.parquet`), dataset images and renders, `data/` and `runs/` folders, and any result file over 2 MB.
- The rules are at the end of `.gitignore`. To get one of the local-only files, ask Zhengfei.

## Start here

| Need | File |
|---|---|
| Idea 2 section of the final report (2.66-page main section, 1.98-page appendix, ICML 2026 style) | [final_idea2_submission/](final_idea2_submission/) · preview [paper/idea2_preview.pdf](final_idea2_submission/paper/idea2_preview.pdf) |
| Every number in that section, with SHA-256 of its source file | [final_idea2_submission/evidence/claims_final.md](final_idea2_submission/evidence/claims_final.md) |
| Figures (PDF + PNG) | [final_idea2_submission/figures/](final_idea2_submission/figures/) |
| Items still to confirm before submission | [final_idea2_submission/paper/disclosure_idea2.md](final_idea2_submission/paper/disclosure_idea2.md) (`[CONFIRM]` lines) |
| Post-report round (no MMSI): combined system on a sealed proxy test | [idea10_integration/RESEARCH_REPORT.md](idea10_integration/RESEARCH_REPORT.md) |

## Part 1: results in the final report (MMSI-Bench, 1,000 items, Qwen3-VL-8B)

| RQ | Question | Headline | Folders |
|---|---|---|---|
| RQ1 | Does a LoRA adapter trained on VGGT pose text plus pseudo-labels help on MMSI? | Raw 30.2% → adapter + pose text 35.3% (s42) / 34.6% (s123). Versus raw: +5.1 pp, p = .003. Versus the pose-text hint alone: +2.6 pp, p = .13. The adapter helps camera motion and camera–object questions. It hurts object–object (29 → 23/94) and multi-step (72 → 56/198). | `idea6_geoground_vggt` |
| RQ2 | Single-object reference frames: is the reader or the geometry the bottleneck? | With verified evidence, routing + deadband gets 24/24 pairs, against 2/24 for images only. VGGT focal length is overestimated ~2× at 128 px but ~1.0× at 256 px. Raising MOVi input to 256 px: 55 → 68/96. | `idea7_*`, `idea8_vggt_motion_bias`, `idea9_vggt_geometry_generalization` |
| RQ3 | Two-object cross-view grounding (router + high-recall proposals + 3D identity) | On fresh external data: Hypersim 14/17 vs 5/17; ARKitScenes 12/12 vs 6/12. On MMSI obj–obj it does not transfer: 26/94 vs raw 27/94. The router could not resolve the reference frame for 55/94 items. | `idea8_two_obj_routing`, `idea9_two_obj_transfer` |
| RQ4 | Learned multimodal reader vs symbolic offloading (432 MOVi answers) | LoRA reader 334/432 vs deterministic pipeline 304 (p = .002). A refit two-parameter threshold reaches 328, a text-only LoRA 347, and the reader with images withheld 342. It learned routing and a deadband, not visual fusion. Not tested on MMSI. | `idea9_learned_frame_reader` |

Earlier pilots, kept for the record:
- `idea4_fused_grounding`, `idea4_visual_reasoning`: Qwen + VGGT grounding pilot and visual-workspace reasoning.
- `idea5_learned_grounding`: two-frame referred-object grounding on DAVIS.
- `checkpoint_idea2`: midterm checkpoint figures and poster.

## Part 2: post-report round, MMSI left untouched (2026-12-01)

MMSI-Bench was not opened in this round. All claims come from a proxy benchmark built from fresh Hypersim and ARKitScenes rooms:
- dev split: 100 items;
- sealed test split: 302 items, run once.

The agent prompts are in [next_round_prompts.md](next_round_prompts.md).

| Part | Folder | Question | Verdict |
|---|---|---|---|
| P0 | `idea10_proxy_bench` | Build an MMSI-like proxy benchmark | Built and sealed. Its dev split reproduces MMSI's camera–object gain (7 → 15/25) but not the object–object harm. |
| P1 | `idea10_convention_router` | Explicit reference-frame conventions + frame-fit gate | **Pass.** Accepted answers 47/50 vs best baseline 13/50. The old pipeline scored 16/54. |
| P2 | `idea10_learned_router` | Small LoRA router that parses questions into frame specs | **Pass.** Exact parse 275/280 vs few-shot frozen 228/280. |
| P3 | `idea10_multiview_adapter` | Adapter trained on N-view inputs | **Partial.** Multi-view items 13/25 vs 9/25 on dev (underpowered); the gain is only on camera-trajectory questions. |
| P4 | `idea10_vggt_input_hygiene` | Crop instead of pad VGGT inputs | **Fail.** 22% worse on 16:9 video; keep padding. |
| P5 | `idea10_objobj_pseudolabels` | Better object–object training labels | **Fail.** Grounder labels only 18.6% correct; ground-truth-label adapter 16/30 vs 10/30, p = .18. |
| P6 | `idea10_integration` | Combine the winners: P1 route when gates accept, else P3 adapter | **Pass on the sealed test:** 177/302 (58.6%) vs original adapter 134 (44.4%) and raw Qwen 101 (33.4%). Both comparisons have p < 1e-5 after Holm correction. |

P6 details:
- **Where the gain comes from:** object–object items, where the explicit route answers 46 and gets 41 right, and multi-view camera-trajectory items, where the P3 adapter gets 21/21.
- **Where it loses:** a few multi-view object subtypes fall below raw Qwen or the original adapter, all because of the P3 adapter.
- **MMSI:** a proposal for one locked MMSI run is in §8 of the P6 report. It has not been run; the decision is on hold.

## Rules followed throughout

- Every hypothesis was pre-registered in a `PLAN.md` with a hash-locked `lock.json`.
- Each held-out set ran once.
- Questions were written blind, by separate agents working from answer-free specs.
- Statistics: Wilson intervals, exact McNemar tests, scene-cluster bootstrap.
- MMSI-Bench was never used for training or tuning.
