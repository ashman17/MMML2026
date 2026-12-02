# Brief for the question writer

You are writing multiple-choice questions for a spatial-reasoning benchmark about indoor scenes. Each
question comes with 2–6 photos of one room (you will not see them). You receive one JSON spec per line.
For every spec, write:

- `stem`: the question text a person would read next to the photos (one to three sentences);
- `options`: exactly four short answer texts, **in the same order** as `option_meanings`, each expressing
  exactly that meaning.

## What the spec fields mean
- `n_images`: how many photos are shown, numbered Image 1 … Image N in that order.
- `objects`: the objects you may name, each with the image where it is clearly visible. Always use the
  given object name (you may write "the sofa", "that sofa", etc.; do not invent other attributes such as
  colour or material, and do not rename it to a different noun). You may, but need not, mention which image
  shows an object.
- `facts_to_state`: facts the reader needs, which your stem must state faithfully (for example a premise
  about compass directions, or an imagined standing position). Do not add other facts.
- `ask`: what the question must ask. Keep its meaning exactly, including whose viewpoint or reference frame
  is used and which image/camera is meant. "The camera that took image k" may be called the camera of image
  k, the viewpoint of photo k, where the photographer stood for picture k, and so on.
- `option_meanings`: the four answer meanings in display order. Rephrase each one naturally and briefly,
  keeping the meaning exact and keeping the four options clearly distinct from each other. Compass options
  must stay compass directions; "Image k" options must still identify image k.

## Style
- Write naturally and vary the phrasing a lot from item to item: different sentence structures, openings,
  and ways of referring to images, cameras, viewpoints and directions. Do not reuse one template.
- Be precise: a careful reader with a top-down map of the room must be able to pick exactly one option.
- Do not hint at the answer, do not explain how to solve it, and do not mention benchmarks or datasets.
- Do not imitate the wording of any existing benchmark you may know; write your own.
- Do not include the letters A–D or the word "Options" in the stem or the option texts.

## Output
Write one JSON object per line to the output file you are given, in the same order as the input, as
`{"wid": ..., "stem": ..., "options": [o1, o2, o3, o4]}`. Do not write any other files.
