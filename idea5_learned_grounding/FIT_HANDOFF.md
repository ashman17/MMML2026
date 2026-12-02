# Agent assignment — fit and evaluate the amended Ref-DAVIS experiment

**Execution scope when Alex sends this assignment.** Implement the reader amendment, fit the two prespecified heads, run one frozen Ref-DAVIS17 validation, and return the result. Stop after external validation, including if it passes. MMSI transfer is a separate decision. Work only inside `11777Project/MMML2026/idea5_learned_grounding/`. Preserve the other agent's edits. Read PROPOSAL.md and the current code before changing anything.

**Question.** Given a phrase naming an object in frame 1, does using its visual appearance from that frame improve its mask in frame 2 and a frozen Qwen reader’s displacement answer? Compare learned correspondence with independent localization, fixed correspondence and raw QA. The new evidence establishes that Qwen can use accurate horizontal coordinates. The value of learned linking remains open.

## 1. Start from the completed runs

- Reuse the existing Modal volume `mmml-idea5-davis`, data at `/work/local/data`, and historical artifacts at `/work/local/run`. Local copies are in `local/run/`. The audit already passed with 847 train, 240 development and 482 eligible validation rows. This is an audit count, not a validation result.
- Verify the original letter pilot scored 11/24 in both arms. In `reader_diagnostic.json`, independently recompute balanced accuracy from the stored predictions. Confirm both samples have 24 development items, eight per label, no shared (video, frame, object) key, and a coordinate gain of at least 0.10 in each. Expected counts are 9/24 raw and 16/24 with gold x in each sample. The samples share ten videos. Preserve the failed pilot and the diagnostic's historical `fit_authorized: false`.
- Create a sibling run, e.g. `local/run_word_x_v1/` and its Modal equivalent. Record the amendment, parent manifest/audit/pilot/diagnostic hashes, model revisions, data split, sampling seed, environment and new code hashes. Use the audited manifest as input. The existing `experiment.run` checks the original implementation hashes and then requires `pilot.json["passed"]`; `modal_run.main` also branches on that original pilot. Add an explicit amended entry point using the verified diagnostic and this assignment. Leave the historical entry point and files reproducible. Do not rerun the old pilot, edit its result, or remove its guard.

## 2. Implement the exact reader that passed

- Use `reader_diagnostic.py::prompts` and `parse` as the reference. Raw gets its exact images-only prompt. All three evidence arms get the exact two-x prompt, substituting their predicted x values for the gold values. Preserve four decimal places, frame order, phrase, threshold, wording, preprocessing, greedy decoding, eight output tokens and Qwen revision `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`. Use `Reader.ask`; the current `Reader.answer` still generates letters and includes y coordinates.
- Give the production formatter only the phrase and the two predicted x values. Validation rows contain gold centers. Passing an entire validation row to the diagnostic prompt builder risks accidentally giving Qwen the answer. A missing center renders as `unknown` in the corresponding slot. Keep that row in every denominator. No signed difference or direction label in the evidence.
- Unit-test byte-for-byte parity with the diagnostic raw and coordinate prompts on a development fixture. Deliberately supply predicted centers different from gold and verify that only predicted values appear. Test missing masks and displacements immediately below, at and above ±0.10. Verify that an unrecognized reply counts as an error, and that the original failed pilot still stops the historical workflow.

## 3. Fit and freeze

1. Check remaining Modal spend against the original $15 project cap, counting both earlier jobs. Use one L40S, no concurrent workers, and at most the approved four combined GPU-hours for fitting and external validation, shortened if necessary to stay within the remaining cap. Keep MMSI off the command line and off the worker.
2. Smoke-test on a handful of **training** pairs. Verify a mask matches the target image dimensions, source and target IDs refer to the same instance, both features are finite, and both heads receive gradients. Estimate throughput including the Qwen calls for the secondary phrase-swap pairs. Count the smoke test against the cap.
3. Fit on all 847 training rows. Keep CLIPSeg and Qwen frozen. Use the existing foreground-weighted visual prototype, cosine similarity, preprocessing, initialization, optimizer, epochs and BCE-plus-Dice loss. The learned head uses the frame-1 prototype. The matched independent head pools its prototype from frame 2. Each learns two coefficients and one bias. Fixed correspondence uses coefficients [1,1,0]. Keep the source-center estimate identical across evidence arms.
4. Save both heads, their training loss summaries, exact model revisions and the checksums of the weights and evaluation code. Confirm finite weights and predictions before accessing validation images. Reuse a completed fit only when its input, code and model hashes match. No hyperparameter or prompt selection on official validation.

## 4. Run official validation once

Use the existing deterministic sample of up to 120 official validation rows as the primary paired cohort. Run raw, independent, fixed and learned arms on the same rows. Additional objects from the same frames serve the swap analysis and do not enlarge the primary denominator. For safe recovery, persist completed items with the frozen configuration identity and resume only missing predictions. If time or budget expires early, report incomplete coverage and do not treat partial results as a completed gate.

| Record | Reason |
|---|---|
| Item key, phrase, label, predicted centers, missing-center flags, raw reply and parsed answer per arm | Reconstruct the result and detect reader or coverage failures |
| Target-mask IoU and deterministic displacement from predicted centers | Separate localization, thresholding and Qwen interpretation. Round only for prompt serialization; flag any cases where displayed precision changes the arithmetic class |
| Per-class counts, confusion matrix, raw accuracy and balanced accuracy | The reader classified 0/8 unchanged items correctly even with true centers on confirmation |
| Paired corrections and harms, mean target-mask IoU and learned-minus-independent 95% intervals | Reuse the existing 2,000 paired video-bootstrap draws, seed 777. Report retained draws when a resample lacks a class |
| Same-images phrase swap and wrong-source feature swap | Count both-correct QA pairs among pairs with different gold motions. Separately measure the change in target IoU when only the source prototype is replaced. Report objects, pairs and distinct videos |

## 5. Apply the original decision rule and report

Advance only if **all** hold on the primary cohort: learned mean target-mask IoU exceeds independent and fixed by at least 0.05 each; learned QA balanced accuracy exceeds raw, independent and fixed by at least 0.05 each; both learned-minus-independent paired 95% lower bounds (IoU and QA) are above zero. Report the wrong-source IoU drop separately. An absent drop leaves the identity explanation unsupported even if another metric improves.

Return a one-page result with a four-arm table, exact denominators, paired intervals, dead-band error breakdown, swap results, fitted coefficients, actual runtime/spend or labeled estimate, app ID, artifact paths and pass/fail. If masks improve but QA is flat, compare the deterministic readout to Qwen, especially on unchanged items. If fixed matching ties learned matching, report how much uncertainty remains around the value of fitting. If everything passes, recommend whether to open MMSI next. In every case, this assignment ends with the external result.
