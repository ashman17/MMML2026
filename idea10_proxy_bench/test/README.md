# idea10_proxy_bench — SEALED TEST SPLIT

**No agent may read, list, sample, embed or run anything on `test/` until P6.**

This folder holds the 302-item test split of the MMSI-free proxy benchmark (built in P0). Its SHA-256 hashes
(`test/items.jsonl` and every image) are recorded in `../lock.json`. P1–P5 use `dev/` only. P6 runs each arm on
test exactly once, after its own pre-registration, and checks the hashes against `lock.json` first.
