# Blinded visual-workspace annotation rubric

This is a visual evidence audit. Inspect the original photographs and question
stem. Do not inspect answer choices, gold labels, human reference rationales,
or model predictions while screening or constructing states. Do not use the
older language-audit guide: it was written for a different task.

## 1. Eligibility screening

Every selected item needs an `include` or `exclude` decision, reviewer identity,
and a reason in `screening.csv`, before real inference begins.

Include when two views show a static scene, the question asks for horizontal
position/orientation relative to a camera or region, and a qualitative planar
workspace is a reasonable representation. Camera motion between observations
does not itself make the scene dynamic. Unknown or difficult geometry is not
a reason to exclude a question merely because it might be hard to answer.

Exclude when the intended task needs object motion, metric distances/sizes,
pitch or roll, vertical relations, route planning, or when a static horizontal
interpretation cannot be established from the images and stem. Record the
specific reason. Do not pick only examples with easy correspondences or useful
sketches. The automatic text screen can have false positives and false negatives;
the pilot measures only this screened scope, not all MMSI categories.

After freezing, do not replace excluded examples or change eligibility in
response to model outcomes. If a protocol defect is discovered, preserve the
original run and document a new protocol version and selection.

## 2. Author a state

Enter your actual name in `author`. Edit only the state fields defined by
`state.schema.json`; the root cannot contain an answer or explanation field.

- Give distinct landmarks stable IDs (`e1`, `e2`, ...). Include bridge landmarks
  when necessary, even if absent from the question stem.
- Ground observations with a normalized point or bounding box. Pixel axes are
  x right/y down. A point identifies a visible landmark; a box bounds the
  referred instance, not every object of that category.
- Use unique observation IDs (`o1`, `o2`, ...). List supporting image IDs.
- Add explicit correspondence links. Similar category or color alone does not
  establish that two observations are the same physical instance. Use tentative
  links when alternatives remain; do not silently force a match.
- Set Image 1 camera to position `[0,0]` and heading `0` as the coordinate gauge.
  This is a convention, not an inferred pose. Schematic +y is its forward
  direction, +x is right, and positive headings turn clockwise.
- Preserve the actual requested frame in `query_frame`, even when it is Image 2
  or an object-facing frame. Do not silently interpret every query in Image 1.
- Supply other schematic positions/headings only when supported. They are
  qualitative hypotheses within [-1,1], not measured 3D coordinates. A model
  may recover a heading while location remains unknown, or vice versa.
- Record `null` for unknown geometry and explain uncertainty. Do not place an
  unobserved object at the origin for convenience.
- Evidence notes describe visual support or ambiguity. Do not write the final
  queried relation, an option letter, or a solution rationale into labels/notes.

Human geometry may already simplify the problem substantially; this is
deliberate assistance in Stage A. Matching text controls receive all of that
same information, including numerical schematic coordinates.

## 3. Independent second review

The reviewer must be a different person from the author. Inspect the original
views, textual state, and its rendered board. Check target-instance grounding,
identity links, camera directions, coordinate conventions, requested frame, and
whether unknown geometry was invented. Check that diagram labels remain visible
when cameras or landmarks coincide. Review observations and inferences separately.

Discuss corrections using only the blinded packet. Preserve unresolved ambiguity
as tentative or unknown. The reviewer then runs `review-annotation` with their
actual name and review notes. This records the current state hash. Any later
state modification requires a fresh review. Never fill reviewer identities or
reviewed status automatically to unblock a run.

## 4. Audit model-generated intermediate states

Use the separate generated `audit/index.html` and `audit/reviews.csv`. Final
answers are withheld. Judge each state independently of whether a solver was
ultimately correct. The four fields ask whether an error is present:

| Field | What counts as an error |
|---|---|
| `grounding_error` | A marked point/box identifies the wrong visible instance or misses the intended landmark |
| `correspondence_error` | A supported identity link joins different instances, or a necessary clearly identifiable match is omitted |
| `reference_frame_error` | Camera axes, facing direction, original image identity, or the query's requested frame are misrepresented |
| `schematic_error` | Supplied relative layout conflicts with the images or unsupported geometry is presented as known |

Allowed values are `yes`, `no`, `unknown`, and `not_applicable`. Use `unknown`
when available evidence cannot decide, and `not_applicable` when the state has
no relevant claims. An empty state must not earn a "no errors" score for facts
it never represented. Record missing useful evidence in notes; coverage is
reported separately from error presence. A tentative statement can still be
wrong, but retaining a genuinely ambiguous alternative is not itself an error.

These are state-level error labels, not entity precision/recall. For each yes,
cite the entity/observation/camera ID and supporting view. For unknown, explain
what evidence is missing. Scores use yes/(yes+no), with unknown/not-applicable
counts explicitly separate. The analysis checks state hashes before using labels.

## 5. Synthetic calibration

Six separate diagrams exercise left, right, front, behind, and two rotated
camera frames. The photographs are deliberately replaced by schematic fixtures;
only map reading is tested. Inspect these diagrams before running Qwen calibration.
They do not certify real-scene correspondence or pose construction. An AI's
software/visual check is not a substitute for the human annotations above.
