# idea10_integration (P6): do the round-1 winners combine on the sealed P0 test?

Pre-registration. Written 2026-12-01, after the ≤ 5-item smoke tests and **before** any full dev run and before
anything in `idea10_proxy_bench/test/` is read. MMSI-Bench is never opened, listed or run, and no step of this task
ends in an MMSI run (SHARED RULES §1). Every earlier folder is read-only; this task writes only in
`idea10_integration/` (plus its own Modal volume `mmml-idea10-integration`).

## 1. Inputs: what passed and failed in round 1 (from each report's "Final status")

| Part | Folder | Verdict | Key numbers |
|---|---|---|---|
| P0 proxy benchmark | `idea10_proxy_bench` | built + sealed | dev 100 items / 38 scenes; test 302 / 145 scenes (cam–cam 60, cam–obj 80, obj–obj 82, multi-view 80). Dev: raw 28/100, idea6 adapter 45/100 |
| P1 convention frames + frame-fit gate | `idea10_convention_router` | **passed** (G1–G3) | routing 54/54 executable, 30/30 abstain; accepted 47/50 vs F2 13/50 (+68 pp, p = 1.1e-9); gate rejects 46/54 mismatches, accepts 54/54. Hypersim, 2 views, n = 54 |
| P2 LoRA router (L8) | `idea10_learned_router` | **passed** (G1–G5) | exact parse 275/280 vs 228/280 (+16.8 pp); convention stratum 98/100 vs 60/100; end-to-end with **oracle** masks 206/210. Feeds P1 via `router_v3.from_p2()` |
| P3 multi-view adapter c | `idea10_multiview_adapter` | **partial** (G1, G3 pass; G2 fail) | P0 dev ≥ 3 images: c 13/25 vs a 9/25 (p = .39); all dev c 54 vs a 45/100; gain confined to camera-trajectory items (6/6 vs 2/6) |
| P4 crop rule for VGGT | `idea10_vggt_input_hygiene` | **failed** (G2) | RE10K rotation error ×1.22; downstream D1/D2 null. Keep current pad@518 preprocessing |
| P5 GT-label obj–obj adapter D | `idea10_objobj_pseudolabels` | **failed** (G1′ p = .18) | obj–obj D s42 16/30 vs A 10/30; D s123 11/30. Not used |

P0 dev has already been the evaluation set of P3 and P5. Here it is used **only to choose rules**; every claim comes
from the sealed test.

## 2. Components (all frozen; nothing is retrained)

- **Explicit route (P1, locked code, imported read-only):** router → P1 extractor (`modal_extract.py`, a copy of P1's
  with volume/app/chunking changes only) → `pipeline_v3.readout` with `frames_v3` → two gates, both with P1's locked
  thresholds: stability (s4 ≥ 0.8 and s1 ≥ −2) and frame-fit (clause audit passes and verifier P(yes) ≥ τ = 0.95,
  `idea10_convention_router/lock.json["system"]["framefit_tau"]`). Facing premises use P1's `orientation.py`.
  - **Scope (fixed a priori, not tuned):** only items with exactly 2 images (P1's pipeline and evidence are 2-view)
    whose four options are all directions under the option normalizer below. All other items skip this route.
  - **Option normalizer** (`common.option_direction`): maps option wording to a direction string that
    `frames_v3.option_angle` reads; non-directional options (objects, image numbers, turn sizes) → not eligible.
    Written on dev wordings; on dev it agrees with P0's `options_canonical` on 100 % of directional items
    (cam_pos_card disagreements are only because `frames_v3` cannot parse the canonical word "backward"; those items
    are never routable). Agreement on test will be reported after the run (diagnostic only).
- **Routers:** `v3` = P1 router v3 (frozen Qwen3-VL-8B, P1 prompt); `l8` = P2 LoRA router lora8_s42, mapped with
  `router_v3.from_p2()`. Question text only (no options, no images).
- **Adapters (VLM answerers):** `raw` (Qwen3-VL-8B), `orig` (idea6 `boot_lora_pose_text` seed 42; pose text on 2-image
  items only = P0's baseline protocol), `c` (P3 adapter c seed 42; N-view pose text on every item). VGGT poses use the
  current preprocessing (pad to square, 518 px), copied from P3 — P4's crop rule failed and is not used.

## 3. Arms (pre-registered; all run on the same 302 test items)

| Arm | Definition |
|---|---|
| RAW | raw Qwen3-VL-8B |
| ORIG | original adapter (idea6 `boot_lora_pose_text` s42), P0 baseline protocol |
| C | P3 adapter c s42, N-view pose text, every item |
| P1_ALONE | router v3 → explicit route if both gates accept; else ORIG |
| P2_ALONE | router l8 → explicit route if both gates accept; else ORIG |
| FULL | router rule R* → explicit route if both gates accept; else adapter A2* (2-image items) / A3* (≥ 3 images); if the adapter's reply has no parseable letter, RAW's answer |

R*, A2*, A3* are fixed on dev (§4). For every composed arm, an unparseable adapter reply falls back to RAW.

## 4. Rules fixed on P0 dev (procedure fixed now, before any full dev run)

Dev runs: VLM arms raw/orig/c twice (run 1, run 2) in the identical job configuration; the explicit route
(routing + extraction + verifier + facing) twice. Rules use **run 1 only**; run 2 is for rerun noise (§6).
1. **Adapters A2*, A3*** ∈ {orig, c}, chosen separately for 2-image and ≥ 3-image items by dev accuracy on that
   bucket with no explicit route; tie → orig.
2. **Router rule R*** ∈ {v3, l8, v3>l8, l8>v3} ("x>y" = x's explicit answer if accepted, else y's if accepted), chosen
   by FULL's dev accuracy over all 100 items with A2*, A3* fixed; ties → the earlier entry in that list.
3. Nothing else is tuned: gate thresholds, τ, the explicit scope, prompts, decoding and preprocessing are fixed above.
The chosen rules are written to `results/dev_rules.json` and hashed into `lock.json` before test.

## 5. Primary metric, hypotheses and tests (P0 test, run once)

- **Primary metric:** overall accuracy of FULL on the 302 test items (k/n, Wilson 95 %).
- **H1 (primary family, Holm at α = .05 over the two tests):** FULL > ORIG and FULL > RAW, exact two-sided McNemar on
  paired items; a hypothesis is supported only if its Holm-adjusted test rejects **and** the difference is positive.
  Scene-cluster bootstrap 95 % CI (10,000 resamples over scenes) reported for every difference.
- **Secondary (reported, not gated):** every arm vs RAW and vs ORIG; FULL vs C; per type (cam–cam, cam–obj, obj–obj,
  multi-view), cross-view vs co-visible (P0 `stratum`), 2 vs ≥ 3 images, per subtype; explicit-route coverage and
  accepted accuracy, with RAW/ORIG/C on the same accepted items; the source of every FULL answer. Every category
  where FULL is below ORIG or RAW is listed in the report.
- **Statistics:** Wilson 95 % intervals, exact McNemar, scene-cluster bootstrap; k/n printed everywhere
  (P1's `stats.py`, imported read-only).

## 6. Rerun noise

Inference is as deterministic as practical: every model call runs one item at a time (batch size 1) on the same GPU
type (L40S), bf16, sdpa attention, greedy decoding, pinned model revisions, identical images and prompts, and every arm
runs in the same job configuration. Residual bf16 nondeterminism is **measured**: on P0 dev, raw/orig/c are each run
twice and the explicit route is run twice, giving per-arm flip counts and a FULL run-1 vs run-2 flip count. The test
report states, next to every test difference, the expected number of rerun flips on n test items
(dev flip rate × n) and whether the discordant-pair imbalance |b − c| exceeds it.

## 7. Held-out protocol

- Test questions were written blind by P0 (SHARED RULES §4); this task writes no new questions.
- Before test: `lock.json` hashes this plan, all code, the dev rules, the upstream read-only files used, and P0's
  test hash. Then **stop and ask Zhengfei** before unsealing. After approval, `TEST_UNSEALED.json` is written, P0's
  `lock.json` hashes are verified, and each test step runs exactly once (any rerun is recorded in the report).
- Overlap check after unsealing: P3's training rooms were drawn to exclude P0's whole pool (dev and test);
  scene ids of test items are listed in the report.

## 8. Compute and budget

Modal, L40S. Cap $20 for this task. Smoke tests (≤ 5 items) are done (~$0.5). Estimates: full dev ~$5 (two passes),
test ~$7. Stop and ask before the first full GPU run (dev) and before test.

## 9. Deliverables

`PLAN.md`, `lock.json`, code (`common.py`, `build_inputs.py`, `modal_text.py`, `modal_extract.py`, `modal_vlm.py`,
`score.py`, `make_lock.py`), `results/*.json` with per-item rows, `RESEARCH_REPORT.md` opening with "Final status".
If the test results justify it, the report ends with a written proposal for one locked MMSI run, for Zhengfei to
decide; no MMSI run is made here.

---

## Addendum D1 (2026-12-01, after the dev runs, before any test data is read)

**Dev runs used** (`results/dev_runs.json`): routing pass 1 `results/dev_route_p1_full_20261201_203049`, extraction
`results/dev_extract_p1_full_20261201_204314`, verifier `results/dev_verify_p1_full_20261201_204314`, facing
`results/dev_orient_p1_full_20261201_211706`, VLM run 1 `results/dev_vlm_run1_full_20261201_203137`; second passes for
noise: routing p2, extraction/verifier/facing p2 (`results/dev_explicit_p2.json`), VLM run 2. One explicit-route attempt
(pass 1, attempt 1) started before routing had written its output and ran on the 4-item smoke payload; it was discarded
unused (`results/discarded/`).

**Rules fixed by the §4 procedure** (`results/dev_rules.json`):
- A2* = **c** (2-image dev items: c 41/75 vs orig 34/75); A3* = **c** (≥ 3 images: c 13/25 vs orig 8/25).
- R* = **v3**. FULL dev accuracy: v3 58, l8 56, v3>l8 58, l8>v3 58 /100; v3 wins the tie by list order.
  So FULL = router v3 → explicit route if stability + frame-fit gates accept (2-image, directional items) → else c → raw
  if unparseable.

**Dev picture (rules were chosen on these items, so FULL's dev numbers are optimistic):** RAW 30, ORIG 42, C 54,
P1_ALONE 46, P2_ALONE 45, FULL 58 /100. Explicit route (v3): 28 eligible, 13 accepted, 10/13 correct (c 6/13 on the
same items); all accepted items are object–object.

**Rerun noise on dev (§6), measured:** in the fixed job configuration every VLM arm is bit-stable: raw, orig, c each
100/100 identical between run 1 and run 2. Routing (v3, l8) 100/100 identical. The explicit route (extraction, verifier,
facing rerun) changes 2/28 eligible items; FULL run 1 vs run 2: **99/100 identical** (1 flip, p0d-0094), accuracy 58 vs
58. Expected rerun flips of FULL on the 302 test items ≈ 0.01 × 302 ≈ 3. For contrast, the same arms run by P3 on
A100-80GB agree with this configuration on only 96–97/100 dev items (orig 45 there vs 42 here): the ~4 % flips seen in
round 1 come from GPU type / job configuration, which is why every test arm runs in this one configuration.

**Secondary arm added after seeing dev: FULL_STAB** (exploratory; not in the primary family; reported with its
provenance). Same as FULL, but the explicit answer is used whenever the **stability** gate accepts; the frame-fit gate
(audit + verifier) is ignored. Reason: on dev the frame-fit gate rejected 11 explicit answers whose letter was right in
all 11 cases (verifier P(yes) < 0.95 on 5 ego, 3 premise_dir, 1 observer item; audit on 2 facing items). On dev, where it
was discovered, FULL_STAB scores 66/100 (explicit 21/24 accepted correct; c 9/24 on those items), vs FULL 58/100
(8 vs 0 discordant). Secondary tests on test, reported without multiplicity correction: FULL_STAB vs FULL, vs C,
vs ORIG, vs RAW (exact McNemar + scene-cluster CI). The primary hypotheses, arms and Holm family of §5 are unchanged.

**Spend so far:** ≈ $5 of $20 (Modal billing for the p6 apps, smoke + both dev passes). Test estimate ≈ $6–7.
