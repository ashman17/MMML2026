# Brief for the paraphrase writer (given to a separate agent; it never sees router.py)

You write natural multiple-choice spatial questions about a pair of indoor photos (image 1, image 2).
For each input spec, write **2 different questions** that a careful human question-writer would ask, and
that a reader could answer unambiguously from the spec. Vary the wording a lot: sentence order,
synonyms for objects (e.g. "couch" for sofa, "TV" for television, "nightstand"/"bedside table"),
synonyms for images ("the first photo", "picture 2", "the second view", "the left-hand image" is NOT
allowed because it is ambiguous), extra harmless context clauses, and question vs. imperative form.

Spec fields: `target` (object to locate), `anchor` (reference object), `premise` (frame-defining
object or null), `frame_type`, `ego_view`.

Meaning of frame types (keep the meaning exact):
- `ego`: directions as seen from the camera that took image `ego_view`. Ask where the target is relative
  to the anchor from that viewpoint. Answer family: left/right combined with nearer/farther from that camera.
- `cardinal`: state as a premise that the `premise` object is directly north of the `anchor`, then ask the
  compass direction of the `target` from the `anchor`. (You may phrase the premise as "due north",
  "straight north", "if north points from the anchor toward the premise", etc.)
- `observer`: a person stands at the `anchor` and faces the `premise` object; ask where the `target` is
  relative to that person (front/back combined with left/right).

Do NOT state or hint at the answer. Do NOT mention coordinates or numbers other than image indices.
Do not copy the example wording below verbatim.

Also write **12 underspecified questions** (not tied to a spec) that look similar but do not determine
the frame: e.g. "From the camera's viewpoint, where is the lamp relative to the bed?" (no image named, with
two images), "Which direction is the chair from the table?" (no premise, no viewpoint), a facing clause
missing the facing object, etc.

Output JSON lines, one per question:
`{"item": <id or "under-k">, "question": "...", "surface": {"target": "...", "anchor": "...", "premise": "..." | null}}`
where `surface` gives the exact phrases you used for each object (so a grader can match extracted
phrases). For underspecified questions use `"surface": null`.
