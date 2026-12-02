# Round 2: fixing the answer-space cue (pre-registration, 2026-12-01)

Status: written before any round-2 wording, training data or model output existed. The round-1 plan, lock and results (`PLAN.md`, `lock.json`, `results/test_*`, `results/legacy_r_*`) are final and unchanged. Their held-out sets are spent and are **not** reused here.

## 1. Problem and hypothesis

Round 1's L8 router passed every gate on the blind test set (275/280). On idea8's legacy set, however, it abstained on answerable questions that never name the answer space, for example "where is the TV relative to this person?" (2 of its 3 misses). Every round-1 training card and blind brief named the answer space, so L8 may have learned "an answer space is named" as a cue for answerability.

**H2.** Adding 1,000 cue-free training wordings removes this failure without hurting cued wording or abstention calibration.

## 2. Data

- **Training (`data/train_v2.jsonl`).** The round-1 training set (3,200 rows, unchanged) plus about 1,000 cue-free rows.
  - The cue-free rows come from 500 new synthetic specs (`specs/train_cf_specs.jsonl`, seed 20261203): ego 20%, cardinal 30%, observer 30%, abstain 20%.
  - Four Sonnet agents wrote 2 wordings per spec by hand. Their cards forbid spelling out the possible answers. The agents saw only these cards.
- **Fresh eval specs (`build_v2.py`, seed 20261202).** They come from the round-1 scene split. Every (item, parse) pair used in round-1 dev or test is excluded, and the order is shuffled so position does not reveal the stratum.
  - **v2 dev:** 85 items (dev scenes): 50 cue-free answerable, 15 cued answerable, 20 abstain (5 contested).
  - **v2 test:** 200 items (test scenes, 35 of them ARKitScenes): **120 cue-free answerable**, **40 cued answerable** and **40 abstain** (9 contested). Abstain briefs also forbid listing answers.
  - Cue-free briefs: "ask where/which way it is … Do NOT spell out the possible answers".
- **Wording.** Two new blind Opus agents wrote the wordings, one for dev and one for test. Neither is a round-1 author, and both saw only their answer-free brief file. Every v2 test item is checked by hand before inference.

## 3. Arms (same decoding as round 1)

| Arm | What |
|---|---|
| F0 | router_v2 (frozen) |
| F1 | few-shot frozen, prompt revision 2, **unchanged** from round 1 (no new tuning) |
| L8 | round-1 adapter `lora8_s42` (unchanged) |
| **L8v2** | same recipe (r = 16, α = 32, lr 5e-5, 2 epochs, seed 42) on `train_v2.jsonl` |
| L2 | round-1 2B adapter (descriptive only) |

No hyperparameter or prompt is tuned in round 2. v2 dev is used only to check that the pipeline runs and to report dev numbers.

## 4. Gates (v2 test, run once)

| Gate | Role | Rule |
|---|---|---|
| **V1a** | primary | exact(L8v2) on the 120 cue-free answerable items ≥ 90% |
| **V1b** | primary | exact(L8v2) − exact(L8) on the 120 cue-free answerable items > 0, McNemar p < .05 |
| **V2** | primary | no regression vs L8: exact on the 40 cued answerable items ≥ L8 − 5 pp, **and** false-accept on the 31 uncontested abstain items ≤ L8 + 5 pp |
| V3 | secondary | replicates round-1 G1 on fresh wording: exact(L8v2) − exact(F1) ≥ +10 pp, p < .05, on all 200 items |
| V4 | secondary | end-to-end oracle answers on the 160 answerable items: L8v2 − L8 ≥ −3 pp |

- **H2 verdict.** H2 is supported iff V1a, V1b and V2 all pass.
- **If L8 itself handles cue-free wording well**, V1b can fail even though L8v2 is fine. The report would then say the round-1 weakness did not generalize beyond the legacy items, rather than claiming a fix.
- **Statistics.** Same as round 1: Wilson intervals, exact McNemar, scene-cluster bootstrap.
- **Descriptive extras.** L8v2 on round-1 dev (140), as a regression check on non-held-out data, and every metric by stratum.

## 5. Budget

Training L8v2 is about 8,400 steps (~41 min, ~$1.4). Inference for 5 arms on v2 dev and test is about $0.6. Round 2 should therefore cost about $2, for a total of about $6 of the $10 cap. Zhengfei is asked before the one-time v2 test inference.

## 6. Log

- **v2 dev, existing arms (run after this plan was written).** F0 49/85, F1 75/85, L8 80/85 (cue-free 47/50), L2 79/85.
  - L8's 3 cue-free misses are abstentions on story-wrapped questions. It also misses one story-wrapped cued item.
  - This suggests the legacy failure may be about narrative framing more than the missing answer space. The gates above are unchanged.
- **L8v2 training.** 4,200 rows (3,200 round-1 rows + 1,000 cue-free), 8,400 steps, 40 min, final loss 0.0001.
  - 190 of the 1,000 cue-free rows say "which/what compass direction". That names the answer type but never lists options.
  - No cue-free row contains a left/right, front/behind or near/far list.
- **L8v2 on dev** (the first attempt failed on a local DNS error before any output; the retry succeeded):
  - v2 dev: 81/85 (cue-free 48/50, cued 13/15, abstain 20/20, FA(u) 0/15), against L8 80/85.
  - round-1 dev: 138/140, against L8 137/140.
  - No regression. The gates are unchanged.
- **v2 test wordings.** All 200 were checked by hand with no exclusions (`wordings/v2_test_review.json`). 0/120 cue-free items contain an answer-space list.
- **v2 test (2026-12-01, after lock_v2 and Zhengfei's approval).** Run once for all five arms; no rerun. Scored with `score_v2.py v2_test`.
  - Gates: V1a pass, **V1b fail**, V2 pass, V3 pass, V4 pass. **H2 not supported.** Details are in RESEARCH_REPORT.md §10.
