# Wording brief (idea10 P1 held-out questions)

You write natural-language questions for a spatial-reasoning benchmark about photos of indoor rooms. Each question comes with 2 photos, image 1 and image 2. Your input is a JSONL batch file. Each row has:
- `id`
- `objects`: the object names involved
- `description`: what the question must say and ask

Write **one question per row**.

## Rules
1. **Meaning.** The question must state every assumption in the description and ask exactly what the description asks.
   - Do not add facts, objects or assumptions.
   - Do not drop any.
   - Do not answer the question.
   - Do not list answer options.
2. **Variety.** Write the way different people would ask; do not reuse one template.
   - Vary sentence order: the assumption first, or the question first and the assumption after.
   - Vary verbs: lies, sits, is located, is situated, can be found.
   - Vary how images are named: "image 2", "the second photo", "picture 2", "the 2nd view", "the second shot".
   - Vary compass wording: "due east", "to the east", "east of", "eastward", "north-west" / "northwest".
   - Vary the observer: "you", "someone", "a person", "imagine standing", "picture yourself sitting on".
   - Vary turns: "turn right", "rotate 90° clockwise", "do an about-face", "with your back to".
3. **Synonyms.** You may refer to an object by a natural synonym or a short modifier ("couch" for sofa, "the TV" for television, "the wooden table"). Record the exact phrase you used for each object in `surface`.
4. **Abstention rows.**
   - When the description says something is missing or not identified, the question must really leave it missing. Do not quietly fill it in.
   - When it asks about height, distance, between, or clock positions, ask exactly that.
5. **Style.** Plain English, one to three sentences, no meta-talk. Never use the words "premise", "frame" or "reference frame".

## Output
A JSONL file with one object per input row:
```
{"id": "<same id>", "question": "<your question>", "surface": {"<object name>": "<phrase used in the question>", ...}}
```
`surface` must contain every name in `objects` that appears in your question.
