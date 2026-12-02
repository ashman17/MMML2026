# Router v3 parse schema (idea10_convention_router, P1)

Status: draft, written 2026-12-01 before any model run. It may change during P1 dev tuning. Any change will be recorded here before `lock.json` is written.

Code:
- `router_v3.py`: flat LLM schema, `normalize`, `parse_reply`, the guard (`to_spec`), `render`, and the scorer `equivalent`.
- `frames_v3.py`: nested spec, readout and gold.

## Flat parse (what the LLM emits)
| key | values |
|---|---|
| `frame` | `ego` \| `cardinal` \| `observer` \| `unsupported` \| `unknown` |
| `target`, `anchor` | object phrases. In observer frames, `anchor` = null means "relative to the person"; the origin is then `stand_at`. |
| `ego_view` | image number k ≥ 1 (ego) |
| `north_kind` | `relation` ("S is d of Q") \| `facing` ("S faces d") \| `camera` ("image k taken facing d") |
| `north_subject`, `north_ref`, `north_dir`, `north_view` | premise slots; `north_dir` is 8-way compass. If `north_ref` is null, it defaults to `anchor`. |
| `stand_at` | observer position object |
| `facing_kind` | `toward` \| `away` \| `object_facing` \| `compass` \| `camera` |
| `facing_object`, `facing_dir`, `facing_view` | facing slots (`compass` also needs the `north_*` premise) |
| `turn` | `none` \| `left` \| `right` \| `around` |

`unknown` means under-specified. `unsupported` means well specified but outside the schema: vertical relations, distance, counts, between, clock directions, two-fact premises, or several targets. Both send the item to the fallback.

## Mapping from P2 (`idea10_learned_router/schema.py`)
`router_v3.from_p2()` handles this. It is unit-tested in `tests/test_router_v3.py`.
- **ego** → same fields.
- **cardinal** → `north = relation(subject=pivot, reference=pivot_ref or anchor, direction=pivot_dir)`.
- **observer** → `stand_at = anchor`, `anchor = null`, facing toward `pivot`, with `turn` set by `pivot_dir`:
  - `front` → 0
  - `back` → 180
  - `left` → 90 (the person faced the pivot, then turned right, so the pivot is now on their left)
  - `right` → 270

P2 labels object-intrinsic facing and compound frames as `unsupported`. P1 parses them. Because the two schemas differ here, score P1 against P2 only on the subset P2 can express.

## Scoring
`router_v3.equivalent(pred_spec, gold_spec)` binds phrases with the lenient `same_phrase` (as in router v2). It then requires identical bearings on 24 random worlds. Equivalent parses therefore count as correct: for example, "S south of A" ≡ "A north of S", and "away from X" ≡ "toward X, turn around".
