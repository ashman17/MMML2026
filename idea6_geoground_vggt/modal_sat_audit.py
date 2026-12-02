"""Phase 0b: Direct PyArrow audit of array/SAT parquet files on cheap Modal CPU.

Downloads SAT_test.parquet (88 MB), SAT_val.parquet (283 MB), and SAT_train.parquet (4.56 GB)
directly to `/vol/sat_parquet/` (so later GPU jobs read locally with zero HF download time)
and inspects exact schemas, image counts, question_types, and answer vocabularies.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import modal

APP_NAME = "mmml-idea6-phase0b-sat-audit"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "huggingface_hub>=0.26.0",
        "pyarrow>=18.0.0",
    )
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _inspect_parquet(path: Path, max_rows: int | None = None) -> dict:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(path)
    schema_names = pf.schema_arrow.names
    num_rows = pf.metadata.num_rows

    # Read all non-image columns fast, plus image list lengths via row groups
    non_img_cols = [c for c in schema_names if "image" not in c.lower()]
    img_col = next((c for c in schema_names if "image" in c.lower()), None)

    qtypes = collections.Counter()
    n_imgs_counter = collections.Counter()
    qtype_by_nimgs = collections.Counter()
    answer_vocab = collections.defaultdict(collections.Counter)
    option_sets = collections.defaultdict(collections.Counter)
    examples = collections.defaultdict(list)

    scanned = 0
    cols_to_read = list(non_img_cols)
    if img_col is not None:
        cols_to_read.append(img_col)

    for batch in pf.iter_batches(batch_size=128, columns=cols_to_read):
        n_rg = batch.num_rows
        col_py = {c: batch.column(c).to_pylist() for c in non_img_cols}
        if img_col is not None:
            arr = batch.column(img_col)
            try:
                import pyarrow.compute as pc

                lens = pc.list_value_length(arr).to_pylist()
            except Exception:
                lens = [len(x) if isinstance(x, list) else 1 for x in arr.to_pylist()]
        else:
            lens = [0] * n_rg

        for i in range(n_rg):
            qt = str(col_py.get("question_type", ["UNKNOWN"] * n_rg)[i])
            n_img = int(lens[i]) if lens[i] is not None else 0
            q = str(col_py.get("question", [""] * n_rg)[i])
            ans = str(col_py.get("correct_answer", col_py.get("answer", [""] * n_rg))[i])
            opts = col_py.get("answers", col_py.get("choices", [[]] * n_rg))[i]

            key = f"{qt}|n={n_img}"
            qtypes[qt] += 1
            n_imgs_counter[str(n_img)] += 1
            qtype_by_nimgs[key] += 1
            answer_vocab[key][ans.strip().lower()] += 1
            if isinstance(opts, list):
                opt_sig = " | ".join(sorted(str(o).strip().lower() for o in opts))
                option_sets[key][opt_sig] += 1

            if len(examples[key]) < 4:
                examples[key].append(
                    {
                        "question": q,
                        "answers": opts,
                        "correct_answer": ans,
                        "n_images": n_img,
                    }
                )
            scanned += 1
            if max_rows is not None and scanned >= max_rows:
                break
        if max_rows is not None and scanned >= max_rows:
            break

    return {
        "total_rows": num_rows,
        "scanned_rows": scanned,
        "columns": schema_names,
        "question_types": dict(qtypes.most_common()),
        "n_images": dict(n_imgs_counter.most_common()),
        "qtype_by_nimgs": dict(qtype_by_nimgs.most_common()),
        "top_answers_by_qtype": {k: dict(v.most_common(15)) for k, v in answer_vocab.items()},
        "top_option_sets_by_qtype": {k: dict(v.most_common(10)) for k, v in option_sets.items()},
        "examples": dict(examples),
    }


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=16384,
    timeout=1200,
)
def download_and_audit_sat() -> dict:
    from huggingface_hub import hf_hub_download

    sat_dir = Path(VOLUME_MOUNT) / "sat_parquet"
    sat_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    for fname in ["SAT_test.parquet", "SAT_val.parquet", "SAT_train.parquet"]:
        print(f"Downloading {fname}...")
        local_path = Path(
            hf_hub_download(
                repo_id="array/SAT",
                filename=fname,
                repo_type="dataset",
                local_dir=str(sat_dir),
            )
        )
        vol.commit()
        print(f"Inspecting {fname} ({local_path.stat().st_size / 1e6:.1f} MB)...")
        report[fname] = _inspect_parquet(local_path, max_rows=None)
        print(
            f"  Done {fname}: rows={report[fname]['total_rows']}, "
            f"qtype_by_nimgs={report[fname]['qtype_by_nimgs']}"
        )

    out_dir = Path(VOLUME_MOUNT) / "phase0_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "sat_audit_report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report


@app.local_entrypoint()
def main():
    report = download_and_audit_sat.remote()
    out_path = Path(__file__).resolve().parent / "phase0b_sat_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full SAT audit to {out_path}")
    for fname, d in report.items():
        print(f"\n=== {fname} (total_rows={d['total_rows']}) ===")
        print("  columns:", d["columns"])
        for k, c in d["qtype_by_nimgs"].items():
            print(f"  {k:35s}: {c}")
