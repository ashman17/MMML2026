# Idea 2 for the 11-777 final report: Language-Conditioned Geometric Evidence for Multi-View Spatial QA

This folder is self-contained. It reads the archived experiment folders and never writes to them. It contains the Idea 2 main-body section (2.66 ICML pages), an appendix slice (1.98 pages), drop-in paragraphs for the team's shared sections, figures, tables and an evidence trail for every number.

Preview: [paper/idea2_preview.pdf](paper/idea2_preview.pdf). Pages 1–2 hold the shared-section snippets, pages 3–5 the main section, page 6 the references, and pages 7–8 the appendix.

## Measured length (official ICML 2026 style)

| Part | Pages | How measured |
|---|---|---|
| Idea 2 main section, all floats included | **2.66** | `python scripts/measure_pages.py` (zref positions plus the page geometry the preview writes to its `.aux`; the section starts at a page top) |
| Idea 2 appendix slice | **1.98** | same |
| Shared-section snippets | ~1.3 if all used | the team will use only parts of them |

`paper/icml2026.sty` and `paper/icml2026.bst` are the official files from <https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip> (style v2.0, 2025-10-29), downloaded 2026-12-01. `compile_preview.tex` uses them automatically and falls back to an emulation if they are removed. In the team paper the section will start mid-page and floats will settle differently, so allow a few lines either way. There is 0.09 page of headroom under the 2.75 cap.

## Merging into the team paper (Overleaf)

1. Copy `paper/idea2_main.tex`, `paper/idea2_appendix.tex`, `paper/generated/` and `figures/*.pdf` into the project. Add the figure folder to `\graphicspath`.
2. Preamble needs `amsmath, amssymb, booktabs, graphicx` (ICML loads `natbib`).
3. In the body: `\input{idea2_main}`. After `\appendix`: `\input{idea2_appendix}`. Keep the two `figure*` blocks near the top of `idea2_main.tex`; a `figure*` lands no earlier than the page after its source position.
4. Merge `paper/references.bib` into the team `.bib`. Keys match the checkpoint paper (`yang2025mmsi`, `wang2025vggt`, …).
5. Shared sections: `paper/idea2_shared_snippets.tex` defines `\IdeaTwoAbstract`, `\IdeaTwoIntro`, `\IdeaTwoRelated` (14 Idea 2 citations, grouped), `\IdeaTwoProblem`, `\IdeaTwoMethodology` and `\IdeaTwoConclusion`. Either `\input` the file and call the macros, or paste the text.
6. Disclosure page: start from `paper/disclosure_idea2.md`, and resolve every **[CONFIRM]** before submission.
7. All labels are prefixed `idea2-` to avoid collisions.

## Research arc as presented

Midterm v1 (frozen VLM + VGGT pose text) → **RQ1** geometry-supervised LoRA adaptation on MMSI-Bench → **RQ2** reader deadband vs. VGGT geometry (resolution, padding, gauge) → **RQ3** language-routed two-object grounding with high recall × 3D identity, and one locked MMSI transfer → **RQ4** learned multimodal reader vs. symbolic readout with evidence-only controls. No internal folder or run names appear in the paper text or figures.

## Evidence trail

```bash
python evidence/collect_metrics.py   # archived results -> metrics_final.json, source_manifest.csv, claims_final.md
python scripts/make_figures.py       # metrics_final.json -> figures/*.pdf|png
python scripts/make_tables.py        # metrics_final.json -> paper/generated/*.tex
python scripts/audit_numbers.py      # every number in the .tex must exist in the evidence
cd paper && latexmk -pdf -jobname=idea2_preview compile_preview.tex && cd ..
python scripts/measure_pages.py
```

Run these from this folder with a Python that has matplotlib, pandas, pyarrow and Pillow (here: `~/opt/anaconda3/bin/python`).

- `evidence/source_manifest.csv` lists the 28 archived source files with byte size and SHA-256.
- `collect_metrics.py` does more than copy aggregates. It **recounts** them from per-item rows where they exist (MMSI categories, learned-reader items, MMSI transfer items) and fails on any mismatch. It also computes Wilson intervals, exact McNemar tests and item-bootstrap intervals from item-level correctness.
- `evidence/claims_final.md` is the claim ledger, rendered from `metrics_final.json`.
- `audit_numbers.py` is a **necessary-condition** check. It flags any number in the LaTeX that matches nothing in the evidence, but it cannot tell whether a real number is attached to the wrong claim. Use the claim ledger for that review.

## Points to review

- **RE10K false-motion endpoint.** The deployed lift gives 10% → 61% (true K) → 98% (MOVi factor), so the paper says 98%. The 97% in the brief is the centroid-ray variant (96.7%); both are in `metrics_final.json`.
- **The adapted baseline in RQ3** is the strongest adapted VLM: the RQ1 recipe plus RealEstate10K-derived pairs. It is not the exact RQ1 checkpoint, and the paper says so.
- **Post-hoc attribution.** The 13/2/1 split of MMSI accepted errors and the 3/5 in-convention result were labelled after scoring by reading items. The paper marks them as post hoc.
- **The qualitative MMSI figure panel** shows two MMSI-Bench images. They come from the public benchmark, after the single locked run.
- **Midterm v1 numbers** are parsed from the submitted midterm LaTeX table (`report/idea2_geometric_evidence.tex`).
