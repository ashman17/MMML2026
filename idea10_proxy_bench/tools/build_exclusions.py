"""Build the scene exclusion list for idea10_proxy_bench (read-only scan of earlier folders).

Scans every earlier idea* folder (file names, directory names and text-file contents) for
  - Hypersim scene ids  ai_XXX_YYY
  - ARKitScenes video ids (8-digit) inside ARKit-related files / dirs.
MMSI material is never opened: any path whose lowercase form contains 'mmsi', 'stagec', or that lives in
the root data/, protocol/, reports/, runs/, exports/ directories is skipped without reading.
Over-exclusion is harmless (it only shrinks the candidate pool), so the scan is deliberately greedy.

    python -I tools/build_exclusions.py
"""
from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parents[1] / "data" / "exclusions.json"
SKIP_TOP = {"data", "protocol", "reports", "runs", "exports", "idea10_proxy_bench", ".git"}
TEXT_EXT = {".py", ".json", ".jsonl", ".md", ".txt", ".csv", ".log", ".tex", ".yaml", ".yml", ".tsv"}
INDEX_FILES = {"metadata.csv", "metadata_camera_parameters.csv", "metadata_images_split_scene_v1.csv"}
HS = re.compile(r"ai_\d{3}_\d{3}")
AK = re.compile(r"(?<!\d)(4\d{7})(?!\d)")  # ARKitScenes video ids are 8-digit, 4xxxxxxx


def skip(p: Path) -> bool:
    s = str(p).lower()
    return "mmsi" in s or "stagec" in s


def main():
    hs, ak = defaultdict(set), defaultdict(set)
    for top in sorted(ROOT.iterdir()):
        if not top.is_dir() or top.name in SKIP_TOP:
            continue
        for dp, dns, fns in os.walk(top):
            d = Path(dp)
            if skip(d):
                dns[:] = []
                continue
            dns[:] = [x for x in dns if not skip(d / x) and x not in {"__pycache__", "hf_cache"}]
            rel = str(d.relative_to(ROOT))
            arkit_ctx = "arkit" in rel.lower() or "stageb" in rel.lower() or "cohort_b" in rel.lower() or "questions_b" in rel.lower()
            for name in dns + fns:
                for m in HS.findall(name):
                    hs[m].add(rel)
                if arkit_ctx:
                    for m in AK.findall(name):
                        ak[m].add(rel)
            for fn in fns:
                p = d / fn
                if skip(p) or p.suffix.lower() not in TEXT_EXT or fn in INDEX_FILES:
                    continue  # global dataset indexes (list every scene), not usage records
                try:
                    if p.stat().st_size > 200_000_000:
                        continue
                    txt = p.read_text(errors="ignore")
                except OSError:
                    continue
                r = str(p.relative_to(ROOT))
                for m in set(HS.findall(txt)):
                    hs[m].add(r)
                if arkit_ctx or "arkit" in txt[:200_000].lower():
                    for m in set(AK.findall(txt)):
                        ak[m].add(r)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "note": "Scenes excluded from idea10_proxy_bench because they appear anywhere in earlier idea folders. "
                "Greedy scan (names + text contents); MMSI paths never read.",
        "hypersim": {k: sorted(v) for k, v in sorted(hs.items())},
        "arkitscenes": {k: sorted(v) for k, v in sorted(ak.items())},
        "n_hypersim": len(hs), "n_arkitscenes": len(ak)}, indent=1))
    print("hypersim", len(hs), "arkit", len(ak))


if __name__ == "__main__":
    main()
