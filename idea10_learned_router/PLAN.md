# Idea 10 P2: a learned (LoRA) router vs the prompted frozen router

Status: **pre-registration, 2026-12-01.** No test inference has been run. MMSI-Bench is not read by anything in this folder: no file under `data/` at the repo root, no `protocol/`, and no MMSI prediction file. Earlier folders are read-only; code is imported from them, never edited.

## 1. Question and hypothesis

**Q.** In the learned-reader study (`idea9_learned_frame_reader/`), most of the reader's gain came from *routing*. On the 61 blind questions the frozen router misrouted, the symbolic pipeline got 33, the multimodal LoRA 48 and a text-only LoRA 50. Images added nothing. On MMSI, 13 of 16 accepted-but-wrong items were premise-convention mismatches, because the cardinal frame assumes "pivot due north of anchor" (aggregate numbers, quoted as motivation only). Can a small **text-only** LoRA, trained only on synthetic parses with varied wording, parse questions into the frame schema better than prompted frozen Qwen3-VL-8B? The study looks especially at convention-heavy wording (non-north premises, inverted or heading-form premises, pivots measured from the target, observers with the pivot behind or beside them) and at paraphrased wording.

**H1.** The 8B LoRA router (L8) beats the stronger frozen router by at least 10 pp in exact-parse accuracy on fresh blind wordings, without accepting more unanswerable questions.

## 2. Parse schema (`schema.py`)

The schema is router_v2's slots plus an explicit premise direction. It is one flat JSON object:

- `frame`: ego / cardinal / observer / unknown / unsupported
- `target`, `anchor`
- `ego_view`
- `pivot`, `pivot_ref`, `pivot_dir`

Slot meanings:
- **cardinal:** "<pivot> is <pivot_dir> of <pivot_ref>", with `pivot_dir` one of 8 compass directions. `pivot_ref` may be the anchor or the target.
- **observer:** the person stands at the anchor. `pivot_dir` ∈ {front, back, left, right} gives where the pivot is relative to the person; "facing" the pivot is front.
- **unknown:** under-specified.
- **unsupported:** outside the pipeline, for example object-intrinsic facing, a compass-facing person, distance, between, counts or sizes.
- A deterministic guard (router_v2's, extended) turns any incomplete or pronoun-slot parse into `unknown`.

`schema.readout` is the generalized oracle readout (same math as `idea8_two_obj_routing/cohort/frames.py`). It reproduces the gold labels of all 120 idea8/idea9 cohort items (north premise, facing pivot, ego).

**Coordination with P1 (`idea10_convention_router/`).** P1's draft schema (`SCHEMA.md`, `router_v3.py`) is a superset of this one, and P1 wrote `router_v3.from_p2()` to map P2 parses into it.
- **Contested kinds.** P1 parses object-facing premises and compass-facing observers, while P2 marks them `unsupported`: oracle positions carry no object orientation. These abstain kinds (`n_object_facing`, `n_intrinsic`, `n_compound`) are therefore **contested**. They are excluded from the primary false-accept metric and reported separately.
- **Equivalent premises.** Exact-parse scoring accepts the flipped form of a cardinal premise ("A south of C" ≡ "C north of A").

## 3. Data and splits

| Set | Source | n | Wording |
|---|---|---:|---|
| Train | 1,600 synthetic specs over a 125-noun indoor vocabulary (`build_train_specs.py`). Mix: 17% ego, 33% cardinal, 27% observer, 23% abstain (16 abstain kinds). No scenes and no geometry. | ~3,200 (2 wordings/spec) | 8 Sonnet generator subagents. They see only abstract structured cards (`specs/train_batches/`), never eval briefs, eval wordings or the scorer. They were told to write each question themselves; a first round that used template scripts was discarded (§9 D1). |
| Dev | 140 specs from **dev scenes** (19 Hypersim scenes). Strata: canonical 30, convention 50, paraphrase 25, abstain 35. | 140 | One blind Opus agent, from answer-free briefs only. |
| **Test** | 280 specs from **test scenes** (26 scenes: Hypersim and 12 ARKitScenes scenes). Strata: canonical 60, convention 100, paraphrase 50, abstain 70 (18 contested). | 280 | A **different** blind Opus agent, from answer-free briefs only. Checked by hand, no exclusions (`wordings/test_review.json`). |
| Legacy (secondary) | idea8 `router_eval_r` (62 item + 12 under-specified questions; canonical north/facing conventions). | 74 | idea8's blind author |

- **Scene split.** Specs come from the idea8/idea9 two-object cohorts (`i8_cohort`, `i8_cohort_v2`, `i9_cohort_v3`, `i9_cohort_b`), which have real object names and ground-truth 3D positions. Scenes are split dev/test by a seeded hash; ARKitScenes is test only. `specs/scene_split.json` records every scene ID used (rule 8).
- **Spec filters and caps.** Answerable specs need an oracle-answer margin of at least 12° from the nearest label boundary. Caps: at most 3 specs per (item, frame) and 12 per scene.
- **Blind authoring.** Briefs are plain-language and answer-free (`wordings/*_briefs.txt`). The blind authors saw only their brief file, never the router, prompts, schema, parser or training cards. Dev and test wordings come from different agents on disjoint scenes, so no wording is shared.
- **Training text.** Training uses only the synthetic vocabulary and generator wordings; no dev or test wording is used for training.

## 4. Arms (all text-only; greedy; max 128 new tokens)

| Arm | Model | Prompt | Parse |
|---|---|---|---|
| **F0** router_v2 (deployed) | frozen Qwen3-VL-8B (idea7 pin `0c351dd`) | `idea8_two_obj_routing/router_v2.py`, verbatim | `router_v2.parse_reply` → `schema.from_router_v2` (cardinal ⇒ pivot due north of anchor; observer ⇒ facing the pivot) |
| **F1** few-shot frozen | same | `prompts.FEWSHOT_PROMPT`: long schema description + 11 hand-written examples using objects that appear in no brief or card | `schema.parse_json_reply` (+ guard) |
| **L8** LoRA router | Qwen3-VL-8B + rank-16 LoRA | `prompts.SCHEMA_PROMPT` (short; no examples) | same |
| **L2** small variant | Qwen3-VL-2B-Instruct + rank-16 LoRA | same | same |

**LoRA recipe** (the reader recipe, `idea9_learned_frame_reader/reader/modal_reader.py`, text condition):
- r = 16, α = 32, dropout 0.05, on all attention and MLP projections
- AdamW, lr 5e-5, weight decay 0.01; batch 1 with gradient accumulation 8; cosine schedule to lr/10
- 2 epochs, loss on the answer JSON tokens only, seed 42
- no checkpoint selection

**Dev usage (allowed, all before test):**
- smoke test on ≤ 5 dev items;
- F1 prompt revision on dev only, at most 2 revisions, each logged;
- parser and guard fixes on dev only;
- one dev run of each final arm.

**Comparator rule (fixed now).** The comparator C is whichever of F0 and F1 has the higher exact-parse accuracy on the full dev set; F1 wins ties. C is written into `lock.json` before test inference.

## 5. Metrics

- **Exact parse:** frame plus every slot the gold frame needs, compared with router_v2's lenient phrase match against the blind author's surface phrase or the spec name. Cardinal premises may be flipped. On abstain items, any abstention (`unknown` or `unsupported`) counts as correct.
- **Per-slot accuracy** on answerable items.
- **Abstention calibration:**
  - false-accept = an executable parse on a gold-abstain item, computed on uncontested abstain items (primary) and on all abstain items;
  - false-abstain = abstention on answerable items;
  - per-kind abstention.
- **End-to-end oracle answers:** the parse feeds the explicit pipeline with oracle masks. Each phrase grounds iff it names exactly one of the item's annotated objects. Ground-truth 3D positions and camera poses then go through `schema.readout`, and the result is compared with the oracle gold answer. This isolates routing from grounding. Abstention on an answerable item counts as wrong.
- **Statistics:** Wilson 95% intervals; exact two-sided McNemar on paired arms; scene-cluster bootstrap (10,000) for paired differences. All counts are printed as k/n.

## 6. Gates (on the 280-item test set, run once)

| Gate | Role | Rule |
|---|---|---|
| **G1** | primary | exact(L8) − exact(C) ≥ **+10 pp** and exact McNemar **p < .05** (all 280 items) |
| **G2** | primary | false-accept(L8) ≤ false-accept(C) on the 52 uncontested abstain items (point estimate), **and** false-abstain(L8) ≤ false-abstain(C) + 5 pp on the 210 answerable items |
| G3 | secondary | convention stratum (100): exact(L8) − exact(C) ≥ +10 pp and p < .05 |
| G4 | secondary | end-to-end oracle answers (210): L8 > C with McNemar p < .05 |
| G5 | secondary | canonical stratum (60): exact(L8) ≥ exact(F0) − 5 pp (no regression where router_v2 is already strong) |

- **H1 verdict.** H1 is supported iff G1 and G2 both pass.
- **L2.** L2 is descriptive; the same metrics are reported. A claim that the small model suffices requires L2 to pass G1 and G2 against C as well. That claim is post hoc and labeled as such.
- **Legacy set.** The legacy set is descriptive: exact parse and false-accept for every arm.
- **No reruns.** No second seed or other rerun on test. Any rerun would be reported.

## 7. Procedure

1. Smoke test on Modal with ≤ 5 dev items per arm, plus 8-step LoRA trains for 8B and 2B (`modal run modal_router.py::smoke`).
2. **Stop and ask** before the first full GPU run.
3. Train L8 and L2 on `data/train.jsonl`.
4. Run all arms on dev. Revise F1 at most twice (dev only), then fix C.
5. Write `lock.json` with SHA-256 of: this plan, `schema.py`, `prompts.py`, `score.py`, `modal_router.py`, `build_data.py`, `router_v2.py`, `data/test.jsonl`, `data/train.jsonl`, the test briefs and wordings, the adapter training stats, and C. `modal_router.py::evaluate` re-verifies every hash and refuses to rerun a test arm.
6. **Stop and ask** before test inference. Run test once and score with `score.py test`.
7. Write RESEARCH_REPORT.md.

## 8. Compute

Text-only, short sequences, L40S, with A100 as fallback. Estimates:
- L8 training: about 6,400 steps, ~30–40 min
- L2 training: ~10 min
- Inference: about 4 arms × (140 + 280 + 74) prompts, batched

Expected total is about $4–6. Budget cap: **$10** (set by Zhengfei on 2026-12-01; the prompt left `$[BUDGET]` unfilled).

## 9. Deviations and notes (appended as they happen)

- **D1 (data).** The first four generator agents produced their 3,200 wordings with template scripts: 402–677 distinct sentence skeletons per 800, with artifacts such as "the the". These outputs were set aside unused (scratchpad `gen/templated_unused/`). All 8 batches were regenerated by 8 agents told to compose every question themselves. This happened before any model run.
- **D2 (schema coordination).** P1 had no schema when P2 drafted its own. P1 then published a superset and wrote a mapping, so P2 kept its schema and marked the 3 kinds P1 parses as contested (§2).
- **Smoke (2026-12-01).** `modal run modal_router.py::smoke` ran on 5 dev items with an 8-step LoRA. It used a provisional 600-row train file built from the first hand-written parts.
  - All four arms ran and the parsers worked.
  - The 2B model resolved to `Qwen/Qwen3-VL-2B-Instruct@89644892e4d85e24eaac8bacfd4f463576704203`.
  - Training speed was ~1.8 it/s at batch 1, for both 8B and 2B.
  - Cost was about $0.3.
- **Final training set.** 3,200 rows from 8 hand-writing agents, with 0 rejects and 3,080 distinct wording skeletons. No train question duplicates a dev or test question exactly.
  - 47% of test items share at least one 8-gram with training. All of these are generic answer-space phrases such as "left or right of the X and nearer or farther".
  - Test and dev share 8-grams at the same rate (128/280).
- **D3 (F1 revisions, dev only; before any LoRA output existed).** All three dev runs are archived in `results/dev_rev{0,1,2}/`; prompt texts are in `prompt_history/`.

  | F1 version | Exact | Convention | Abstain | FA (uncontested) | False-abstain | E2E |
  |---|---|---|---|---|---|---|
  | rev0 | 126/140 | 43/50 | 31/35 | 3/26 | 2/105 | 95/105 |
  | rev1 | 127/140 | 45/50 | 30/35 | 3/26 | 2/105 | 97/105 |
  | rev2 | 127/140 | 41/50 | 34/35 | 1/26 | 5/105 | 93/105 |

  - rev1 adds literal premise copying, a no-invented-photo rule, and compass-facing ⇒ unsupported.
  - rev2 replaces the premise keys with literal `premise_subject` / `premise_dir` / `premise_object`, mapped by `prompts.f1_to_schema`.
  - The plan did not fix a tie-break between revisions. Rule chosen now: among revisions tied on dev exact-parse, keep the lower dev false-accept on uncontested abstain items, the stricter comparator on the primary gates. Under this rule **rev2** is final.
  - Remaining F1 errors on dev: inverted premises not flipped (5), pivot measured from the target ⇒ abstains (4), ego with no photo number ⇒ photo 1 (1), an ambiguous "it" (1). The other two are an abstention on a heading-form premise and a narrative wrapper.
- F0 dev (router_v2): 78/140. It is 30/30 on canonical but only 3/50 on convention, because it cannot express non-north premises.
- **Training (2026-12-01).** Each run took 6,400 steps, about 31–32 min on an L40S.
  - L8: final loss 0.0008.
  - L2 (`Qwen3-VL-2B-Instruct@89644892`): final loss 0.0003.
- **Final dev results** (one run per final arm; F1 = rev2):

  | Arm | Exact | Canonical | Convention | Paraphrase | Abstain | FA(u) | False-abstain | E2E |
  |---|---|---|---|---|---|---|---|---|
  | F0 | 78/140 | 30/30 | 3/50 | 14/25 | 31/35 | 1/26 | 6/105 | 47/105 |
  | F1 | 127/140 | 30/30 | 41/50 | 22/25 | 34/35 | 1/26 | 5/105 | 93/105 |
  | L8 | 137/140 | 30/30 | 48/50 | 24/25 | 35/35 | 0/26 | 1/105 | 102/105 |
  | L2 | 136/140 | 29/30 | 49/50 | 23/25 | 35/35 | 0/26 | 1/105 | 101/105 |

  - **Comparator C = F1**, which has the higher dev exact-parse (127 vs 78).
  - On dev, L8 − F1 = +7.1 pp, which is **below** the +10 pp G1 margin. The gates are left unchanged.
- The legacy set (`legacy_r`) is also treated as held-out. It runs once, after the lock.
- **Held-out runs (2026-12-01, after the lock and Zhengfei's approval).** Test (280) and legacy_r (74) ran **once** each, for all four arms, via `modal_router.py::evaluate`, which re-verified every locked hash first. There were no reruns. Scores were computed by `score.py test` and `score.py legacy_r`. Results are in RESEARCH_REPORT.md.
