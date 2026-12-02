"""Phase 0: Cheap CPU-only Modal audit of array/SAT, BLINK, and HF model accessibility.

Downloads/inspects exact schemas, image counts, question_types, and answer vocabularies
for array/SAT and BLINK-Benchmark/BLINK, and caches dataset metadata on the persistent
Modal volume `mmml-idea6-geoground-vggt` so later GPU jobs do zero redundant HF downloads.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import modal

APP_NAME = "mmml-idea6-phase0-audit"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "datasets>=3.0.0",
        "huggingface_hub>=0.26.0",
        "pyarrow>=18.0.0",
        "pillow>=10.0.0",
        "pandas>=2.2.0",
    )
    .env(
        {
            "HF_HOME": f"{VOLUME_MOUNT}/hf_cache",
            "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf_cache/datasets",
        }
    )
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    image=image,
    volumes={VOLUME_MOUNT: vol},
    cpu=4,
    memory=8192,
    timeout=900,
)
def audit_datasets_and_models() -> dict:
    from datasets import get_dataset_split_names, load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    report: dict = {"models": {}, "sat": {}, "blink": {}}

    # 1. Check HF model accessibility (gating / revision info)
    for model_id in [
        "facebook/VGGT-1B",
        "google/siglip2-so400m-patch14-384",
        "google/siglip-so400m-patch14-384",
        "Qwen/Qwen3-VL-8B-Instruct",
        "Qwen/Qwen2.5-VL-7B-Instruct",
    ]:
        try:
            info = api.model_info(model_id)
            report["models"][model_id] = {
                "ok": True,
                "gated": bool(getattr(info, "gated", False)),
                "sha": info.sha,
            }
        except Exception as e:
            report["models"][model_id] = {"ok": False, "error": str(e)}

    # 2. Inspect array/SAT splits using streaming + lightweight parquet scan
    print("=== Checking array/SAT ===")
    try:
        sat_splits = get_dataset_split_names("array/SAT")
    except Exception as e:
        sat_splits = [f"ERROR: {e}"]
    report["sat"]["splits"] = sat_splits
    print("SAT splits:", sat_splits)

    try:
        sat_files = api.list_repo_tree("array/SAT", repo_type="dataset", recursive=True)
        report["sat"]["files"] = [
            {"path": f.path, "size_mb": round(getattr(f, "size", 0) / 1e6, 2)}
            for f in sat_files
            if getattr(f, "size", None) is not None
        ]
    except Exception as e:
        report["sat"]["files_error"] = str(e)

    # Inspect val and test completely (small!), and sample first 6000 of train via streaming
    for split_name, max_rows in [("val", 10000), ("test", 1000), ("train", 6000)]:
        if isinstance(sat_splits, list) and split_name not in sat_splits:
            continue
        print(f"Scanning SAT split={split_name} (up to {max_rows} rows)...")
        try:
            ds = load_dataset("array/SAT", split=split_name, streaming=(split_name == "train"))
            qtypes = collections.Counter()
            n_imgs_counter = collections.Counter()
            qtype_by_nimgs = collections.Counter()
            answer_vocab_by_qtype = collections.defaultdict(collections.Counter)
            examples_by_qtype = collections.defaultdict(list)
            columns = None
            total = 0

            for row in ds:
                if columns is None:
                    columns = list(row.keys())
                total += 1
                qt = str(row.get("question_type", "UNKNOWN"))
                imgs = row.get("image_bytes", row.get("images", []))
                n_img = len(imgs) if isinstance(imgs, list) else 1
                qtypes[qt] += 1
                n_imgs_counter[str(n_img)] += 1
                qtype_by_nimgs[f"{qt} | n_img={n_img}"] += 1

                ans = row.get("correct_answer", row.get("answer", ""))
                ans_norm = str(ans).strip().lower()
                answer_vocab_by_qtype[f"{qt}|n={n_img}"][ans_norm] += 1

                if len(examples_by_qtype[f"{qt}|n={n_img}"]) < 3:
                    examples_by_qtype[f"{qt}|n={n_img}"].append(
                        {
                            "question": row.get("question", ""),
                            "answers": row.get("answers", row.get("choices", [])),
                            "correct_answer": ans,
                            "n_images": n_img,
                        }
                    )
                if total >= max_rows:
                    break

            report["sat"][split_name] = {
                "scanned_rows": total,
                "columns": columns,
                "question_types": dict(qtypes.most_common()),
                "n_images": dict(n_imgs_counter.most_common()),
                "qtype_by_nimgs": dict(qtype_by_nimgs.most_common()),
                "top_answers_by_qtype": {
                    k: dict(v.most_common(12)) for k, v in answer_vocab_by_qtype.items()
                },
                "examples": dict(examples_by_qtype),
            }
        except Exception as e:
            report["sat"][split_name] = {"error": str(e)}

    # 3. Inspect BLINK-Benchmark/BLINK relevant subtasks (val split)
    print("=== Checking BLINK-Benchmark/BLINK ===")
    for subtask in [
        "Multi-view_Reasoning",
        "Spatial_Relation",
        "Relative_Depth",
        "Visual_Correspondence",
    ]:
        print(f"Loading BLINK subtask={subtask} val...")
        try:
            ds = load_dataset("BLINK-Benchmark/BLINK", subtask, split="val")
            ans_counts = collections.Counter()
            n_imgs_counts = collections.Counter()
            examples = []
            for i, row in enumerate(ds):
                n_img = sum(1 for k in ["image_1", "image_2", "image_3", "image_4"] if row.get(k) is not None)
                n_imgs_counts[str(n_img)] += 1
                ans_counts[str(row.get("answer", ""))] += 1
                if i < 4:
                    examples.append(
                        {
                            "idx": row.get("idx", i),
                            "question": row.get("question", ""),
                            "choices": row.get("choices", []),
                            "answer": row.get("answer", ""),
                            "prompt_head": str(row.get("prompt", ""))[:260],
                            "n_images": n_img,
                        }
                    )
            report["blink"][subtask] = {
                "val_rows": len(ds),
                "columns": list(ds.column_names),
                "n_images": dict(n_imgs_counts),
                "answers": dict(ans_counts.most_common()),
                "examples": examples,
            }
        except Exception as e:
            report["blink"][subtask] = {"error": str(e)}

    out_dir = Path(VOLUME_MOUNT) / "phase0_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "audit_report.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    return report


@app.local_entrypoint()
def main():
    report = audit_datasets_and_models.remote()
    out_path = Path(__file__).resolve().parent / "phase0_audit_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full audit report to {out_path}")
    print("\n=== MODELS ===")
    for k, v in report["models"].items():
        print(f"  {k}: {v}")
    print("\n=== SAT SUMMARY ===")
    print("  splits:", report["sat"].get("splits"))
    for sp in ["val", "test", "train"]:
        if sp in report["sat"] and "qtype_by_nimgs" in report["sat"][sp]:
            print(f"  SAT[{sp}] scanned={report['sat'][sp]['scanned_rows']}:")
            for k, c in report["sat"][sp]["qtype_by_nimgs"].items():
                print(f"    {k}: {c}")
    print("\n=== BLINK SUMMARY ===")
    for st, d in report["blink"].items():
        print(f"  BLINK[{st}]: val_rows={d.get('val_rows')}, n_images={d.get('n_images')}, answers={d.get('answers')}")
