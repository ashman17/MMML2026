"""SAT_test retention set: the two-image ego_movement + obj_movement items (46), no evidence. Run from MMML2026/.
  python -B idea9_learned_frame_reader/reader/build_sat_test.py PATH/TO/SAT_test.parquet
(SAT_test.parquet was copied read-only from the idea6 volume: modal volume get mmml-idea6-geoground-vggt /sat_parquet/SAT_test.parquet)"""
import json, random, shutil, sys
from pathlib import Path
import pyarrow.parquet as pq
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from modal_reader import sat_rows  # noqa: E402
recs = [(i, r) for i, r in enumerate(pq.ParquetFile(sys.argv[1]).read().to_pylist())
        if r["question_type"] in ("ego_movement", "obj_movement") and len(r["image_bytes"]) >= 2]
out = HERE / "data" / "heldout_sat_test"
if out.exists():
    shutil.rmtree(out)
(out / "images").mkdir(parents=True)
rows = sat_rows(recs, random.Random(20261201), out / "images", "sattest")
(out / "items.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(len(rows), "SAT_test rows")
