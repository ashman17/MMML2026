"""Sum Modal billing for this task's apps (mmml-idea10-p6-*) since 2026-12-01 (UTC day boundaries)."""
import json, subprocess, sys
out = subprocess.run(["conda", "run", "-n", "11777-project", "modal", "billing", "report", "--start", "2026-12-01",
                      "--resolution", "h", "--json"], capture_output=True, text=True).stdout
rows = json.loads(out[out.index("["):])
by = {}
for r in rows:
    if str(r.get("description", "")).startswith("mmml-idea10-p6"):
        by[r["description"]] = by.get(r["description"], 0) + float(r["cost"])
print({k: round(v, 2) for k, v in by.items()}, "total $", round(sum(by.values()), 2), "(complete hours only)")
