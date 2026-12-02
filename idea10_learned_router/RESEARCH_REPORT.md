# Idea 10 P2: a learned (LoRA) router vs the prompted frozen router

## Final status

**H1 is supported: both primary gates pass on the locked, run-once blind test set (280 items).**

A rank-16 text-only LoRA on Qwen3-VL-8B (L8), trained only on 3,200 synthetic question→parse pairs, parses blind questions into the frame schema far better than the stronger frozen router.

| Gate | Rule (locked in `lock.json`) | Observed | Result |
|---|---|---|---|
| **G1** (primary) | exact(L8) − exact(C) ≥ +10 pp, McNemar p < .05; C = F1 (few-shot frozen), fixed on dev | **275/280 vs 228/280: +16.8 pp**, scene-cluster 95% CI [+12.2, +21.4], McNemar 49 vs 2, p = 1.2e-12 | **PASS** |
| **G2** (primary) | false-accept(L8) ≤ false-accept(C) on uncontested abstain items; false-abstain(L8) ≤ false-abstain(C) + 5 pp | false-accept **0/52 vs 5/52**; false-abstain **4/210 vs 36/210** | **PASS** |
| G3 | convention stratum: L8 − C ≥ +10 pp, p < .05 | **98/100 vs 60/100: +38 pp**, CI [+27.2, +50.0], 38 vs 0, p = 7e-12 | PASS |
| G4 | end-to-end oracle answers: L8 > C, p < .05 | **206/210 vs 163/210: +20.5 pp**, CI [+14.7, +26.3], 44 vs 1, p = 2.6e-12 | PASS |
| G5 | canonical stratum: L8 ≥ F0 − 5 pp | 58/60 vs 60/60 (−3.3 pp; 2 vs 0 discordant, p = .50) | PASS |

What else to know:

- **The dev margin was smaller than the test margin.**
  - On dev, L8 beat F1 by only +7.1 pp (137 vs 127/140), which would have failed G1's +10 pp margin.
  - Two things widened the test gap (§4):
    - (i) The seeded spec sampler drew more of the convention sub-forms F1 handles worst. Inverted premises were 33/70 test convention-cardinal items (10/39 on dev); pivots measured from the target were 35/70 (13/39 on dev).
    - (ii) Within a sub-form, F1 was also less accurate on the test author's wording. Reweighted to dev's sub-form mix, F1 still scores only 55.7% on test convention-cardinal items, against 74% (29/39) on dev.
  - **The size of the margin is sensitive to the convention mix and to the wording author; its direction is not.** L8 is ahead or tied on every stratum of dev and test.
- **On the legacy canonical set, L8 does not beat router_v2** (71/74 vs 72/74, p = 1.0). Two of L8's three misses are observer questions that never name the answer space ("where is the TV relative to this person?"), which L8 wrongly rejects as under-specified. Our blind briefs always asked for the answer space, so the test set could not expose this weakness (§5).
- **The 2B variant almost matches the 8B one** (descriptive, post hoc). L2 scores 269/280 vs L8 275/280 (p = .11; CI [−4.6, 0.0] pp), with false-accept 2/52 and end-to-end 201/210. A router does not need 8B.
- **router_v2 (F0), the deployed router, stays perfect on canonical wording (60/60)**. It gets 5/100 convention items, because it can only express "pivot due north of anchor" and "facing the pivot".
- **Not done:**
  - A second seed. The plan allowed none on test.
  - Integration with P1's convention-aware pipeline. P1 maps our parses through `router_v3.from_p2()`; that is P6's job.
  - Real grounding (predicted masks). The end-to-end numbers use oracle masks only.
  - Any MMSI run. None is proposed here (§7).
- **Round 2, the answer-space-cue follow-up (§10): H2 not supported, and the fix turned out unnecessary.**
  - Pre-registered in `PLAN_v2.md` and `lock_v2.json`; tested on a fresh 200-item blind set.
  - Round-1 L8 already scores **120/120** on questions that never name the answer space.
  - The retrained L8v2 (with 1,000 cue-free training questions) scores 118/120, so the primary gate V1b fails (2 vs 0 discordant, p = .50).
  - The legacy misses were not a systematic answer-space effect. The clearest remaining pattern (post hoc) is story-framed questions ("Your sister is straightening the picture…"), which **both** adapters still sometimes reject.
  - L8v2 shows no regression (V2) and replicates the margin over F1 on fresh wording: 197 vs 177/200, +10.0 pp, p = 1e-5 (V3).
  - **Recommendation: keep round-1 L8** (identical 197/200 on v2 test, and fewer training changes).
- **Spend:** about **$6** of the $10 cap (estimate; §8 and §10).

## 1. Question and design

In the learned-reader study, most of the reader's gain over the symbolic pipeline was routing, and a text-only LoRA routed best (50/61 on frozen-router misroutes). On MMSI, 13 of 16 accepted-but-wrong items were premise-convention mismatches (aggregate numbers from earlier reports, quoted as motivation only). This study tests directly whether a small text-only LoRA beats prompted frozen routing at parsing questions into the frame schema, especially on convention-heavy and paraphrased wording. The full pre-registration is in `PLAN.md` and `lock.json`.

- **Schema** (`schema.py`). router_v2's slots plus an explicit premise: `pivot`, `pivot_ref`, `pivot_dir`.
  - Cardinal: 8-way compass, measured from the anchor or the target.
  - Observer: front, back, left or right of the person.
  - Two abstention labels: `unknown` (under-specified) and `unsupported`.
  - P1 (`idea10_convention_router/`) adopted a superset and maps our parses with `from_p2()`. Three abstain kinds that P1 can parse are "contested" here and excluded from the primary false-accept metric.
- **Arms.** All arms are text-only, decoded greedily.
  - **F0:** router_v2 verbatim.
  - **F1:** a long schema prompt plus 16 examples. It was revised twice on dev only, with revision 2 kept by a pre-declared tie rule (PLAN D3).
  - **L8 / L2:** the reader LoRA recipe (r = 16, α = 32, all attention and MLP projections, lr 5e-5, 2 epochs) on Qwen3-VL-8B or -2B, with a short schema prompt.
- **Training data.** 1,600 synthetic specs, 2 wordings each, written by 8 generator subagents that saw only abstract cards.
  - A first round used template scripts and was discarded (PLAN D1).
  - The final 3,200 questions have 3,080 distinct sentence skeletons.
  - No scenes, no geometry, no eval wording.
- **Eval data.** Specs come from the idea8/idea9 two-object cohorts: real object names and ground-truth 3D positions, split by scene.
  - Dev: 140 items, 19 Hypersim scenes.
  - Test: 280 items, 26 scenes including 12 ARKitScenes scenes. Test strata: 60 canonical, 100 convention, 50 paraphrase-hard (distractors, pronouns, reordering, stories) and 70 abstain.
  - Two different blind agents wrote the dev and test wordings from answer-free briefs.
  - All 280 test items were checked by hand, with no exclusions (`wordings/test_review.json`).
  - Every scene ID is in `specs/scene_split.json`.
- **End-to-end metric.** The parse feeds the explicit pipeline with oracle masks: a phrase grounds iff it names exactly one annotated object. Ground-truth 3D positions then go through `schema.readout`, which reproduces all 120 existing cohort gold labels. This isolates routing from grounding.

## 2. Test results (run once, 2026-12-01)

Wilson 95% intervals in brackets.

| Arm | Exact parse | End-to-end (answerable) | False-accept, uncontested | False-accept, all abstain | False-abstain |
|---|---|---|---|---|---|
| F0 router_v2 | 157/280 (56%) [50.2, 61.8] | 100/210 [41.0, 54.4] | 5/52 | 11/70 | 8/210 |
| F1 few-shot frozen (C) | 228/280 (81%) [76.5, 85.6] | 163/210 [71.5, 82.7] | 5/52 | 5/70 | 36/210 |
| **L8 LoRA 8B** | **275/280 (98%)** [95.9, 99.2] | **206/210** [95.2, 99.3] | **0/52** | 1/70 | 4/210 |
| L2 LoRA 2B | 269/280 (96%) [93.1, 97.8] | 201/210 [92.1, 97.7] | 2/52 | 2/70 | 4/210 |

**By stratum (exact parse):**

| Stratum | F0 | F1 | L8 | L2 |
|---|---|---|---|---|
| Canonical (60) | 60 | 56 | 58 | 57 |
| Convention (100) | 5 | 60 | **98** | **98** |
| Paraphrase-hard (50) | 33 | 47 | 50 | 46 |
| Abstain (70) | 59 | 65 | 69 | 68 |

**By frame (answerable):**

| Frame | F0 | F1 | L8 | L2 |
|---|---|---|---|---|
| Ego (36) | 36 | 36 | 35 | 34 |
| Cardinal (93) | 28 | 52 | 91 | 90 |
| Observer (81) | 34 | 75 | 80 | 77 |

**By dataset (exact):**

| Dataset | F0 | F1 | L8 | L2 |
|---|---|---|---|---|
| Hypersim | 126/220 | 177/220 | 215/220 | 211/220 |
| ARKitScenes | 31/60 | 51/60 | 60/60 | 58/60 |

**Per-slot accuracy (answerable, 210):** premise (pivot object + direction) F0 62/174, F1 128/174, L8 171/174, L2 167/174. Target, anchor and frame are each ≥ 199/210 for F0, L8 and L2, but 173–174/210 for F1, which loses them whenever it abstains.

**Paired comparisons** (exact parse unless noted; discordant counts favor the first arm named):

| Comparison | Δ | Scene-cluster CI | Discordant | McNemar p |
|---|---|---|---|---|
| L8 − F1 | +16.8 pp | [+12.2, +21.4] | 49 vs 2 | 1.2e-12 |
| L8 − F0 | +42.1 pp | [+34.6, +49.5] | 121 vs 3 | 3e-32 |
| L2 − F1 | +14.6 pp | [+9.4, +19.7] | 46 vs 5 | 2.3e-9 |
| L8 − L2 | +2.1 pp | [0.0, +4.6] | 8 vs 2 | 0.11 |
| L8 − F1, end-to-end | +20.5 pp | [+14.7, +26.3] | 44 vs 1 | 2.6e-12 |

**Abstention by kind** (abstained / n; L8). Every kind is n/n, except the contested object-facing kind at 5/6.
- F1's misses: `u_ego_no_view` 3/6 (it invents photo 1) and `u_pronoun` 4/6.
- F0's misses: `n_compound` 1/6, `u_pronoun` 3/6, `u_ego_no_view` 4/6 and `n_intrinsic` 5/6.

## 3. Where the frozen routers fail and the LoRA does not

1. **Premise conventions (F0 by construction, F1 by behavior).**
   - F0 cannot represent a non-north premise or a non-facing observer, so 95/100 convention items fail.
   - F1 can represent them but systematically fails two sub-forms:
     - (a) **Inverted premises**, where the anchor or target is stated relative to the pivot ("the chair is due southwest of the fireplace"). F1 often keeps the stated direction but swaps the roles. Test accuracy was 8/33 on these (dev: 3/10), even after two prompt revisions that told it to copy the relation literally.
     - (b) **Pivots measured from the target** ("the table is due south of the TV … where is the table from the chair?"). Here F1 tends to output `unknown`. It scores 16/35 on these on test, against 11/12 on anchor-referenced straight premises.
   - L8 scores 69/70 across all convention-cardinal sub-forms on test and 46/47 on observer items with the pivot behind or beside the person (F1: 42/47; it drops to 8/12 when the pivot is on the right).
2. **Over-abstention.** Of F1's 36 false abstentions:
   - 23 were the model's own `unknown`;
   - 6 called a compass question `observer`, on narrative wording such as "Hanging out on the couch, which compass direction…";
   - 7 were cardinal parses with an empty premise.
   All are model errors; the deterministic guard only converts the last two groups into abstentions that are already wrong. F1 abstains on 17% of answerable test items, L8 on 1.9%.
3. **Abstention calibration** improves alongside coverage instead of trading against it. L8 rejects all 52 uncontested unanswerable items. These include camera questions with no photo number, where both frozen routers invent "photo 1", and pronouns with no antecedent.
4. **L8's five test errors:**
   - three answerable items labeled `unsupported`/`unknown` (test-028, test-065, test-147);
   - one long ego question where the anchor was dropped;
   - one contested object-facing item accepted, with the parse `pivot_ref = "front"`, which would fail grounding.

## 4. Dev results and the dev→test shift

| Dev (140) | Exact | Convention | Abstain | FA(u) | False-abstain | E2E |
|---|---|---|---|---|---|---|
| F0 | 78 | 3/50 | 31/35 | 1/26 | 6/105 | 47/105 |
| F1 (rev2) | 127 | 41/50 | 34/35 | 1/26 | 5/105 | 93/105 |
| L8 | 137 | 48/50 | 35/35 | 0/26 | 1/105 | 102/105 |
| L2 | 136 | 49/50 | 35/35 | 0/26 | 1/105 | 101/105 |

- **The margin was +7.1 pp on dev and +16.8 pp on test.**
- **Mix.** Dev's 39 convention-cardinal items were dominated by the heading form ("walking from Y to X is heading D"): 19/39, which F1 handles (18/19). Test's 70 were mostly inverted (33) and target-referenced (35) premises, with only 12 heading forms. Both mixes came from the same seeded sampler (`build_specs.py`, round-robin over candidate kinds, with scene and item caps). Nothing was chosen after seeing results; the test set was built and hand-checked before any model ran.
- **Wording.** F1's within-sub-form accuracy is also lower on test. The comparisons below are dev → test:

  | Sub-form | F1 dev | F1 test |
  |---|---|---|
  | Inverted, from target | 2/3 | 5/16 |
  | Heading, from anchor | 12/13 | 3/6 |
  | Straight, from target | 2/4 | 5/13 |
  | Observer, pivot on the right | 4/4 | 8/12 |

  The sub-form counts are small, but together they say the test author's phrasings were harder for the prompted model. L8 stayed at or near ceiling on every sub-form of both splits (test: 69/70 convention-cardinal, 46/47 convention-observer).
- **Reweighting (post hoc, descriptive).** Reweighting test convention-cardinal items to dev's sub-form mix gives F1 55.7% vs L8 99.2%. So the convention gap is not an artifact of the test mix alone. But with a dev-like mix and a dev-like author, the overall G1 margin would plausibly have been near the +10 pp threshold, as on dev.

## 5. Legacy canonical set (idea8 `router_eval_r`, 74 questions; descriptive; run once after the lock)

| Arm | Exact | Answerable | Under-specified flagged |
|---|---|---|---|
| F0 router_v2 | 72/74 | 61/62 | 11/12 |
| F1 few-shot | 69/74 | 58/62 | 11/12 |
| L8 | 71/74 | 59/62 | 12/12 |
| L2 | 66/74 | 56/62 | 10/12 |

- **No arm differs significantly from L8.** L8 − F0 is −1.4 pp (2 vs 3 discordant, p = 1.0); L8 − F1 is +2.7 pp (p = .69); L8 − L2 is +6.8 pp (p = .18).
- **This set is router_v2's home ground:** north premises, facing observers, and idea8's question style. F0 was developed on its sibling set and scored 61/62 tuples there in idea8.
- **L8's three misses are all abstentions on answerable questions:**
  - "Picture 1: from that camera's perspective, how is the chair positioned relative to the dining table?";
  - two observer questions that ask "where is the TV relative to this person / from your point of view?" without naming the answer space.

  The training cards and both blind briefs always named the answer space ("left/right, nearer/farther", "front/back + left/right"). L8 appears to have learned that cue as a sign of answerability. **This is a real gap in the training distribution:** add cue-free wordings to the training data before deployment.
- **L2 is weaker here** (66/74), which suggests the 2B adapter generalizes less beyond its training style.

## 6. Interpretation

- **Routing is a language problem, and a small text-only LoRA solves it** on this schema, as the reader study suggested.
- **The frozen few-shot router fails in two places:**
  - premise conventions whose surface form conflicts with the slot roles (inversion, target-referenced pivots);
  - deciding when a question is answerable.
- **Two prompt revisions aimed at those conventions did not fix them on dev** (126 → 127 → 127). The LoRA, trained on 3,200 varied synthetic questions, handles them almost perfectly on blind wording from unseen authors, object vocabularies and scenes, real ARKit scenes included.
- **The 2B adapter is nearly as good**, so the router can be cheap.
- **With oracle masks, the routing gain carries straight to answers:** 163 → 206 of 210 for F1 → L8.
- **Limits:**
  - **Answer-space cue: tested in round 2 and ruled out as a systematic effect.** On the legacy set, L8 rejected two questions that do not name the answer space (§5). Round 2 tested this directly: L8 scored 120/120 on fresh cue-free questions (§10). The clearest residual pattern is story framing (post hoc).
  - **Wording authors.** Both training and test wordings were written by LLM subagents. The test author was a different agent (Opus) from the training generators (Sonnet), worked from differently formatted specs and was blind to the schema. Still, the distribution is LLM-written English, not human benchmark questions.
  - **Two-object only.** The study covers two-object frames only; single-object image/scene routing (the reader study's 61 misroutes) was not re-tested.
  - **Oracle masks.** End-to-end uses oracle masks; real grounding errors would add on top.
  - **Contested kinds.** These depend on P1's schema decisions.
  - **Convention mix.** The size of the G1 margin depends on it (§4).

## 7. What is left, and MMSI

- **Integration (P6).** Feed L8 (or L2) parses through `router_v3.from_p2()` into P1's convention-aware pipeline and the real grounder, and evaluate on the locked proxy benchmark (`idea10_proxy_bench/`).
- **Single-object routing.** Add image/scene frames to the schema and training mix, then re-test on the reader study's blind MOVi wordings.
- **Second seed.** Train one before any claim that depends on L8 vs L2.
- **Story framing.** Round 2 showed the remaining failure is story-framed questions, not the missing answer space. Add story-wrapped wordings to training if P6 sees this.
- **MMSI.** No MMSI run is warranted from this task alone. The router has passed its own gates, but an MMSI Pos. Obj.–Obj. run would test router + grounder + conventions together. Under the round's protocol that belongs after P6 passes on the proxy benchmark, and the decision is Zhengfei's.

## 8. Cost

Modal L40S at about $2/h including CPU and memory. Request-time estimates:

| Step | Cost |
|---|---|
| Smoke test (5 items, 8-step trains, 2B download) | ~$0.3 |
| L8 training (6,400 steps, 31 min) | ~$1.1 |
| L2 training (6,400 steps, 32 min) | ~$1.1 |
| Dev inference (F0, F1 × 3 revisions, L8, L2) | ~$0.6 |
| Test + legacy inference | ~$0.5 |
| **Total** | **≈ $3.6–4.0** of the $10 cap |

## 9. Files

- `PLAN.md`: pre-registration and deviation log (D1 discarded templated data; D2 P1 schema coordination; D3 F1 revisions and tie rule).
- `lock.json`: 21 SHA-256 hashes, the comparator and the gates. `modal_router.py::evaluate` re-verified every hash before the test run. After the test run, the other 20 locked files still match their hashes. PLAN.md had one line appended to record the held-out run, so its lock hash refers to the pre-test version.
- `schema.py`, `prompts.py`, `build_specs.py`, `build_train_specs.py`, `build_data.py`, `modal_router.py`, `score.py`: code.
- `specs/`: dev and test specs (answer-free briefs + gold), training cards, and the scene split.
- `wordings/`: blind dev and test wordings, briefs, the test hand review, and the hand-written training generations.
- `data/`: model-ready rows (`train`, `dev`, `test`, `legacy_r`).
- `results/`:
  - raw outputs per split and arm (`{split}_{arm}.json`);
  - per-item rows (`{split}_per_item.jsonl`);
  - reports (`{split}_report.json`);
  - training stats (`train_*.json`);
  - F1 dev revisions (`dev_rev{0,1,2}/`);
  - logs.
- `prompt_history/`: F1 revisions 0 and 1.

## 10. Round 2: is the answer-space cue a real weakness? (pre-registered in `PLAN_v2.md`, `lock_v2.json`)

**Why.** On the legacy set, round-1 L8 rejected two observer questions that never named the answer space. Every round-1 training card and blind brief had named it.

**What.**
- **Training.** 1,000 hand-written cue-free questions (500 new specs × 2) were added to the 3,200 round-1 rows, and L8v2 was trained with the same recipe: 8,400 steps, 40 min.
- **Eval specs.** New specs from the same scene split, with every round-1 (item, parse) pair excluded.
- **Blind authors.** Two new blind authors, one for v2 dev (85 items) and one for v2 test (200 items). The test set has 120 cue-free answerable, 40 cued answerable and 40 abstain items, and all 200 were checked by hand.
- **No retuning.** F1 and the round-1 adapters were not retuned.

**v2 test (run once; Wilson 95% intervals in brackets):**

| Arm | Exact | Cue-free (120) | Cued (40) | Abstain (40) | FA (uncontested 31) | False-abstain (160) | End-to-end (160) |
|---|---|---|---|---|---|---|---|
| F0 router_v2 | 102/200 [44.1, 57.8] | 42 | 24 | 36 | 1/31 | 6 | 71 |
| F1 few-shot | 177/200 [83.3, 92.2] | 105 | 34 | 38 | 2/31 | 12 | 139 |
| L8 (round 1) | **197/200** [95.7, 99.5] | **120** | 37 | 40 | 0/31 | 2 | 157 |
| L2 (round 1) | 193/200 [93.0, 98.3] | 116 | 37 | 40 | 0/31 | 3 | 154 |
| L8v2 | **197/200** [95.7, 99.5] | 118 | 39 | 40 | 0/31 | 1 | 157 |

**Gates:**

| Gate | Rule | Observed | Result |
|---|---|---|---|
| V1a | L8v2 cue-free ≥ 90% | 118/120 = 98.3% [94.1, 99.5] | pass |
| **V1b** | L8v2 > L8 on cue-free, McNemar p < .05 | 118 vs 120 (0 vs 2 discordant, p = .50; CI [−4.3, 0.0] pp) | **fail** |
| V2 | no regression: cued ≥ L8 − 5 pp; FA ≤ L8 + 5 pp | cued 39 vs 37/40; FA 0/31 vs 0/31 | pass |
| V3 | L8v2 − F1 ≥ +10 pp, p < .05 (all 200) | +10.0 pp (21 vs 1, p = 1.1e-5; CI [+6.3, +14.3]) | pass |
| V4 | end-to-end L8v2 − L8 ≥ −3 pp | 157 vs 157/160 | pass |

**H2 is not supported.** The primary gates are V1a, V1b and V2, and V1b fails. **The reason is that L8 had no cue-free weakness to fix**: it answered all 120 fresh cue-free questions correctly.

**What the errors show:**
- **L8 (3 misses, all on cued items).**
  - Two are **story-framed** questions that it labels unknown or unsupported: "Your sister is straightening the picture and … turns to face the door…" and "You're giving a friend a tour of your study and set up an imaginary compass…".
  - The third is an anchor slip on a heading-form premise.
- **L8v2 (3 misses).**
  - It still rejects the "sister" question.
  - It makes 2 role mix-ups on cue-free cardinal items: the premise object replaces the anchor in t2-032, and target and anchor are swapped in t2-156.
  - So the added data fixed one story item and one heading-form item but introduced two role errors. Net change: 0 (2 vs 2 discordant, p = 1.0).
- **Story framing is the residual weakness.** It also accounts for 3 of L8's 5 v2-dev misses (d2-041, d2-046, d2-064), so it is the clearest pattern across round 2. This is post hoc and was not anticipated in either plan.
- **The legacy misses remain unexplained.** The two legacy observer misses that prompted round 2 are short plain questions, not stories. With 120/120 on fresh cue-free questions, they look like isolated failures on idea8's wording style rather than a systematic cue dependence.

**Replication.** The fresh v2 test reproduces round 1's main finding on new wording.
- Both LoRA routers beat the few-shot frozen router: L8 vs F1 is +10.0 pp, 22 vs 2 discordant, p = 3.6e-5, CI [+5.9, +14.8].
- Both LoRA routers beat router_v2 by a wide margin: L8 vs F0 is +47.5 pp.
- The 2B adapter is close behind: 193/200 vs 197/200 (p = .22).
- F1's 23 errors are 12 false abstentions, 8 premise errors, 2 false accepts and 1 other.

**Recommendation.** Use round-1 L8 (or L2 when cost matters) in P6. L8v2 is not better. If P6's own data shows story-framed misses, add story-wrapped training wordings.

**Round 2 cost (estimate):** L8v2 training ~$1.4, dev inference ~$0.5, test inference ~$0.3, about $2.2 in all. The task total is **about $6 of the $10 cap**.

**Round 2 files:**
- `PLAN_v2.md`, `lock_v2.json`
- code: `build_v2.py`, `build_data_v2.py`, `modal_router_v2.py`, `score_v2.py`
- specs: `specs/v2_*`, `specs/train_cf_*`
- wordings: `wordings/v2_*`, `wordings/train_gen_cf/`
- data: `data/v2_dev.jsonl`, `data/v2_test.jsonl`, `data/train_cf.jsonl`, `data/train_v2.jsonl`
- results: `results/v2_{dev,test}_*`, `results/train_lora8v2_s42.json`, `results/dev_L8v2.json`

Round-1 files are unchanged, apart from score reports regenerated on dev with the extra arm.
