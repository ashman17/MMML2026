# Stage C proposal: one locked, zero-tuning run on MMSI-Bench `Positional Relationship (Obj.–Obj.)` (94 items)

Status: **draft for approval. MMSI-Bench has not been opened, and nothing here has run.**
Written 2026-11-30, after Stage A (G2 pass) and Stage B (no-collapse pass). See `PLAN.md` Addenda A2 and B5.

## 1. Question and prior numbers
Does the locked Idea 8 pipeline improve MMSI `Pos. Obj.–Obj.` over the fallbacks? The pipeline is the high-recall candidates + 3D-identity selector + VGGT `dp` readout + the locked s4/s1 gate.

Published numbers on this category (from `idea6_geoground_vggt/RESEARCH_REPORT.md`):

| Arm | Accuracy |
|---|---:|
| Raw Qwen3-VL-8B (**F1**) | 30.9% |
| Act 8 LoRA + pose text (**F2**) | 22.3–25.5% |

Chance is 25%.

## 2. What is locked (nothing is re-tuned)
- **Locked components.** The extractor, sources, all-3 SAM masks, identity selector (d_rel 0.15, occ_tol 0.10, τ_lo −2), readout, router v2, and gate (s4 ≥ 0.8 ∧ s1 ≥ −2) are all as in `idea8_two_obj_routing/lock.json["recall"]` and run through `run_stageA.py` unchanged. The hash checks run before submission.
- **The identity-margin signal is not used.** It failed in Stage A.

## 3. New code needed (adapters only; written and tested before MMSI is opened)
1. **Answer-free bundle.** Reuse idea6's `mmsi_eval_utils.build_answer_free_bundle` read-only. It reads only `id`, `question_type`, `question` and `images`, filtered to `Positional Relationship (Obj.–Obj.)`.
   - Stop if the count is not 94 or if any item does not have exactly 2 images.
   - Answers are read only by the scorer, and only after the prediction file is hashed into `lock.json`.
2. **Option splitter.** Splits the inline options out of the MMSI question text, reusing idea6's `extract_question_stem` and letter parsing. Its output feeds the router (stem only) and F1/F2 (stem + options) in the same format as Stages A and B.
3. **Option → geometry mapper.** A deterministic table maps option text onto planar half-planes or quadrants in the routed frame:
   - left / right;
   - front / behind (in front of / back);
   - nearer / farther (closer);
   - the 8 compass words;
   - two-axis combinations of these.

   The grounded answer is the option whose region contains the predicted planar vector A→B. If 0 options or ≥ 2 options match, or any option contains a word outside the table, the item goes to fallback.

   The table is unit-tested on Stage A/B GT vectors and on option paraphrases written by a blind agent. It is frozen and hashed before MMSI is opened.
4. **No other change.** No prompt, threshold or selector change.

## 4. Arms and decision rule
- **Primary arm, "hybrid-F1".** Use the grounded answer if the router produces a supported frame, the options map, and the locked gate accepts; otherwise use F1.
- **Why F1 is the fallback.** F1 is the stronger published arm on this category. This choice uses earlier published MMSI results only, and is disclosed.
- **Also reported:**
  - hybrid-F2;
  - pure F1 and pure F2, re-run in the same container (sanity check: within ±6 pts of idea6's numbers, or flagged);
  - coverage of the grounded path;
  - grounded accuracy on the covered subset vs F1 on the same subset.
- **Pre-registered success:** hybrid-F1 − F1 ≥ +10 pts **and** exact McNemar p < 0.05 (n = 94, one run). Otherwise it is reported as a null transfer result, with no second run and no re-tuning.
- **Secondary, descriptive:** covered-subset accuracy ≥ 60%.

## 5. Error attribution (post-hoc, descriptive, labelled as such)
- **For every item, the path taken:**
  - router `unknown` or unsupported frame;
  - options unmappable;
  - no candidate (abstain);
  - gate reject;
  - accepted.
- **For every accepted-but-wrong item** (up to 25, images viewed after scoring), one label from a fixed list:
  - wrong instance (wrong object picked);
  - frame mismatch (the question's reference frame is not one of ego / cardinal / observer, e.g. another person's viewpoint);
  - geometry or pose failure (implausible VGGT reconstruction);
  - option-mapping error;
  - gold ambiguous.
- **For the fallback group:** F1 accuracy on fallback items vs on covered items, which shows whether routing picks easier items.

## 6. Risks I expect
- **Coverage.** MMSI `Obj.–Obj.` questions may often use frames outside the router's three types, such as "from the perspective of the person sitting on the sofa" or "facing the window". These go to F1, which caps the possible gain. If coverage is ~30%, a +10 pt gain needs about +33 pts on the covered subset.
- **Image style.** MMSI images are real photos from several sources, long side ≤ 768 px in idea6's normalization. Stage B tested 640×480 real photos only.
- **Statistical power.** With 94 items, +10 pts at p < 0.05 needs roughly ≥ 12 net discordant wins.

## 7. Cost (from measured Stage A/B timings: extractor 51–72 s/item, pilot + fallbacks 13–23 s/item)
| Step | GPU time | Est. cost (L40S ≈ $1.95/h) |
|---|---:|---:|
| Smoke (2 items, both calls) | ~6 min | $0.2 |
| Locked extractor, 94 items | ~95–115 min | $3.1–3.7 |
| Router + F1 + F2 (+ pilot grounding), 94 items | ~25–35 min | $0.8–1.1 |
| Contingency (cold starts) | | $0.5 |
| **Total** | **~2.2–2.7 h** | **≈ $4.6–5.5** |

Spent so far: about $2.5. With Stage C the total would be about $7–8 of the $12 cap.

## 8. Approval needed (two checkpoints)
- **C1 (no MMSI access):** build and unit-test the adapters (§3, items 2–3) on Stage A/B data and blind paraphrases, freeze them, and update `lock.json`. Cost: $0.
- **C2 (opens MMSI):** export the answer-free bundle, run the smoke test and the single full run, score once, and write up. About $5.

Option-vocabulary note: the mapper in §3 is written without seeing MMSI options. If the table misses MMSI's wording, those items fall to F1 and lower coverage; I would not patch the table after seeing MMSI. An alternative is to let C1 read the 94 option strings only (no answers, no images, no model calls) before freezing the table. That is mild test-input exposure, so I recommend against it unless you prefer it.

---
## C1 outcome (2026-11-30; MMSI still not opened)
- **Adapters** (`stageC/adapter.py`):
  - The splitter uses the MMSI-format regexes copied from `analyses/language/common.py`.
  - The option parser maps each option to the set of canonical answers it allows in the routed frame (ego quadrants, observer quadrants, or one compass word). It rejects vertical, metric, clock, object-name and "same/between/next to" options.
  - The wrapper turns the **locked** readout's answer into exactly one MMSI letter, or falls back.
- **Table versions:**
  - v1 was written before any paraphrase was seen (`stageC/adapter_v1_preblind.py`).
  - v2 added three things after the blind **dev** set: foreground/background/deeper as depth words, bare compass abbreviations, and "clock" removed as a reject word because it is an object name.
  - v2 was hashed (`stageC/adapter_v2_hash_before_test.txt`) before the held-out test set was run once.
- **Blind option wordings.** A separate agent wrote 161 dev and 161 test lines without seeing the table:

  | Set | Ego | Observer | Cardinal | Rejected correctly | Total |
  |---|---:|---:|---:|---:|---:|
  | Dev (v1 → v2) | 40 → 48/48 | 48/48 | 35 → 40/40 | 25/25 | 148 → 161/161 |
  | **Held-out test (v2, once)** | 46/48 | 48/48 | 40/40 | 25/25 | **159/161** |

  Both test misses are "toward the camera", which is not in the table. One is read as left-only (lossy), and one falls back. No patch was made after test.
- **Integration replay** (no GPU): all Stage A and B items were pushed through the adapter with options in MMSI's inline format. With canonical wordings, and with blind dev and test wordings, the letters match the locked rows **41/41**, and the gate decisions match too.
- **Scorer dry run** on Stage B evidence reproduces the Stage B numbers: hybrid 14/16, F1 6/16, F2 8/16.
- **Driver guard.** `run_stageC.py` exits unless `--c2-approved` is passed and every frozen Stage C file matches its hash in `lock.json["stageC"]`.
- **Scoring is one pass, in two steps.** `score_stageC.py predict` writes and hashes all arms' predictions. Only then does `score` read the `answer` column. Both steps refuse to overwrite.

C2 remains as proposed in §8: export the answer-free bundle (stop unless it has 94 two-image items), smoke on 2 items, run the full set once, score once, write up. About $5.

---
## C2 outcome (2026-11-30; one run, scored once)
Null: hybrid-F1 26/94 vs F1 27/94 (p = 1.0); coverage 23/94; covered grounded 7/23 vs F1 8/23. 13 of 16 accepted-wrong items are frame mismatches: the locked cardinal frame reads every premise as "due north of the anchor". Details: `RESEARCH_REPORT.md` (Stage C), `PLAN.md` Addendum C2, `stageC/stageC_report.json`, `stageC/attribution_posthoc.json`.
