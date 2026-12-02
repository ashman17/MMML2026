# AI/LLM usage and contributions: Idea 2 (draft for the team disclosure page)

This is a draft. Items marked **[CONFIRM]** must be checked by Zhengfei (and, for shared history, by the team) before the disclosure page is submitted. The course requires disclosing *all* AI use: brainstorming, code, and writing. AI models used *as experimental components* are listed separately from AI used *to develop the project*.

## 1. AI models used as experimental components (part of the method)

These are research objects or pipeline modules; they appear in the paper with citations.

| Model | Role in Idea 2 |
|---|---|
| Qwen3-VL-8B-Instruct | Main VLM (raw, pose-text, LoRA-adapted and learned-reader arms); question router; object localization and zoom-crop verification; pseudo-label generation (localizing objects in SAT images) |
| Qwen2.5-VL-7B-Instruct | Midterm v1 backbone; cross-family adaptation check |
| VGGT-1B | Camera pose, intrinsics, depth and point maps for every geometric arm |
| SAM 2, GroundingDINO, OWLv2, RAFT, CLIPSeg | Masks, open-vocabulary proposals, optical flow, phrase-conditioned segmentation |
| An LLM agent writing blind question sets | Wrote free-form question paraphrases from answer-free specifications without seeing the router or the templates (router test sets, two-object cohorts, the RQ4 blind wordings). Every question was checked by hand before inference. **[CONFIRM: which model/tool was used for this]** |

## 2. AI used to develop the project (brainstorming, code, writing)

| When / what | Tool | How it was used |
|---|---|---|
| Midterm (as disclosed in the submitted midterm report) | Claude Code; Codex | Claude Code: Slurm/PSC workflow and code checks for the original VGGT experiments. Codex: structured-evidence experiments and debugging. |
| Checkpoint (per `checkpoint_idea2/paper/disclosure_draft.md`) | ChatGPT / Codex | Planning; checking archived row counts against frozen cohorts; plotting and poster-export code; drafting paper, poster, captions and presenter notes. |
| Post-checkpoint experiments (benchmark adaptation, reference-frame reader, grounder audit, VGGT geometry study, two-object grounding and transfer, learned reader) | AI coding agents **[CONFIRM: Claude Code and/or Codex, and which model versions]** | Implementing and debugging the Modal/GPU pipelines and analysis scripts, and drafting the per-experiment research reports. Zhengfei designed the research questions and set the pre-registered gates, approved each held-out run (including the single MMSI transfer run), and reviewed the results. **[CONFIRM the split of design vs. implementation]** |
| Final-report consolidation, 2026-12-01 | Claude (Claude Opus 5.5, Claude Code desktop app) | From Zhengfei's written specification: wrote `evidence/collect_metrics.py` (extracting and recounting every metric from archived results, with a SHA-256 manifest), `scripts/make_figures.py`, `scripts/make_tables.py`, `scripts/audit_numbers.py` and `scripts/measure_pages.py`; drafted `idea2_main.tex`, `idea2_appendix.tex`, `idea2_shared_snippets.tex`, `references.bib` and this disclosure; compiled and visually checked the preview PDF. No new experiments were run and no result was changed. **Zhengfei must review all prose and interpretations before submission.** |

Suggested sentence for the team page:

> For Idea 2, AI coding assistants (Claude Code and Codex **[CONFIRM]**) helped implement and debug experiment pipelines and draft internal reports. Claude (Opus 5.5) generated the metric-extraction, plotting and table scripts and drafted the Idea 2 report sections from archived results, under Zhengfei Li's specification and review. An LLM agent wrote blind question paraphrases used as test inputs; all were checked by hand. Research questions, pre-registered gates, held-out run approvals and final interpretations were decided by the student.

## 3. Contributions: Zhengfei Li (Idea 2) **[CONFIRM all]**

- **Idea development.** Took the midterm pose-hint baseline forward into the four research questions of Idea 2: geometry-supervised adaptation; separating 3D extraction from reference-frame readout; two-object cross-view grounding with MMSI transfer; learned vs. symbolic readout. Defined the MMSI-Bench hold-out protocol, external cohorts and pre-registered pass/fail gates.
- **Experiments.** Benchmark adaptation (VLM×VGGT pseudo-labels, LoRA training, full 1,000-item MMSI evaluation, two seeds, Qwen2.5 transfer). Reference-frame reader ladder and routed-deadband interface. Fresh MOVi grounder audit. VGGT focal/resolution/gauge study (MOVi, Hypersim, RealEstate10K). Hypersim and ARKitScenes two-object cohorts and the locked MMSI transfer run. Learned-reader training and controls.
- **Analysis and writing.** Failure attribution, statistical testing, figures, and the Idea 2 sections of the final report (with AI assistance as disclosed above).
- **Shared history.** The submitted midterm credits Mike Pupat with most of the original VGGT pose-hint and trace-judge implementation and execution, and Zhengfei Li with structured-evidence experiments and case review.

Each teammate should add their own section with the same structure (idea development, coding and debugging, literature review, writing).
