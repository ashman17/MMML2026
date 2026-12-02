# Fresh 24-Pair Balanced Reference-Frame Evaluation Set (`eval_24`)

This directory contains **24 fresh verified pairs** (`48` RGB `128×128` frames) sampled exclusively from **untouched public Kubric `MOVi-D` (`shard >= 00001`) and `MOVi-E` (`shard >= 00004`) test shards**, strictly disjoint from:
1. `MMSI-Bench` (`data/MMSI_Bench.parquet` and its source datasets — 100% untouched), and
2. All 24 discovery scenes, shards (`MOVi-D` shard `00000`, `MOVi-E` shards `00000`–`00003`), and image hashes in `../pairs.jsonl`.

Every line of `pairs.jsonl` validates against `schema.json` (identical v1.0 coordinate contract to `../schema.json`) and passes 100% (`24/24`) deterministic geometric verification (`IMAGE_EPS = 0.02`, `SCENE_EPS = 0.05`) prior to any VLM inference.

## Balanced 4-Type × 3-Class Design (`N = 24` Pairs, `48` Questions)

| Pair Type | Pairs | `gold.image` | `gold.scene` | Sub-Cell Breakdown |
|---|---:|---|---|---|
| **1. Stationary object, moving camera** | **6** | `left` / `right` | `still` | `3 × (left, still)` + `3 × (right, still)` (`camera_only`) |
| **2. Camera follows moving object** | **6** | `still` | `left` / `right` | `3 × (still, left)` + `3 × (still, right)` (`both`) |
| **3. Opposite directions** | **6** | `left` / `right` | `right` / `left` | `3 × (left, right)` + `3 × (right, left)` (`both`) |
| **4. Agreement** | **6** | same as `scene` | same as `image` | `2 × (left, left)` + `2 × (right, right)` + `2 × (still, still)` |
| **Marginal Totals (`left / right / still`)** | **24** | **`8 / 8 / 8`** | **`8 / 8 / 8`** | Exact uniform 3-class balance in both frames |
