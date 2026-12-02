"""Act 8 Step 0 (Zero GPU cost, CPU-only): Audit candidate public wide-baseline indoor multi-view datasets
on HuggingFace to find clean, fast-downloading real indoor multi-view pairs with natural 60-180 deg rotations
and ZERO overlap with MMSI-Bench.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

APP_NAME = "mmml-idea6-act8-audit"
VOLUME_NAME = "mmml-idea6-geoground-vggt"
VOLUME_MOUNT = "/vol"

audit_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.26.0", "datasets>=3.0.0", "pyarrow>=18.0.0", "pillow>=10.0.0")
    .env({"HF_HOME": f"{VOLUME_MOUNT}/hf_cache", "HF_DATASETS_CACHE": f"{VOLUME_MOUNT}/hf_cache/datasets"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(image=audit_image, cpu=2, memory=8192, volumes={VOLUME_MOUNT: vol}, timeout=300)
def audit_candidates() -> dict[str, Any]:
    from huggingface_hub import HfApi

    api = HfApi()
    candidates = [
        "MLL-Lab/MindCube",
        "VLyb/MindCube-TinyBench",
        "uva-cv-lab/Dynamic-RE10K",
        "KangLiao/RealEstate10K-Absolute-Camera",
        "ch-chenyu/All-Angles-Bench",
        "jdopensource/JoyAI-Image-OpenSpatial",
        "array/SAT",
    ]
    out: dict[str, Any] = {}
    for repo in candidates:
        try:
            info = api.dataset_info(repo)
            files = [s.rfilename for s in (info.siblings or [])]
            out[repo] = {
                "ok": True,
                "gated": bool(getattr(info, "gated", False)),
                "n_files": len(files),
                "sample_files": files[:15],
            }
        except Exception as e:
            out[repo] = {"ok": False, "error": str(e)[:200]}

    # Also search HF Hub for RealEstate10K or Matterport3D or ScanNet++ parquet datasets
    search_hits = {}
    for q in ["RealEstate10K", "MindCube", "multi-view indoor", "Habitat Matterport"]:
        hits = []
        for ds in api.list_datasets(search=q, sort="downloads", limit=8):
            hits.append({"id": ds.id, "downloads": ds.downloads, "gated": bool(getattr(ds, "gated", False))})
        search_hits[q] = hits

    return {"candidates": out, "search_hits": search_hits}


@app.function(image=audit_image, cpu=2, memory=8192, volumes={VOLUME_MOUNT: vol}, timeout=300)
def inspect_re10k_and_mindcube() -> dict[str, Any]:
    import io
    import zipfile
    from huggingface_hub import HfApi, hf_hub_download
    from PIL import Image

    api = HfApi()
    res: dict[str, Any] = {}

    # 1. Inspect MindCube README
    try:
        readme_p = hf_hub_download("MLL-Lab/MindCube", "README.md", repo_type="dataset")
        res["mindcube_readme"] = Path(readme_p).read_text(encoding="utf-8", errors="ignore")[:3000]
    except Exception as e:
        res["mindcube_readme"] = f"ERR: {e}"

    # 2. Inspect 3 zips from KangLiao/RealEstate10K-Absolute-Camera
    try:
        info = api.dataset_info("KangLiao/RealEstate10K-Absolute-Camera")
        zips = [s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".zip")][:3]
        re10k_samples = []
        for zf_name in zips:
            zp = hf_hub_download("KangLiao/RealEstate10K-Absolute-Camera", zf_name, repo_type="dataset")
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                img_names = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
                txt_names = [n for n in names if n.lower().endswith((".txt", ".json"))]
                img_size = None
                if img_names:
                    with zf.open(img_names[0]) as f:
                        im = Image.open(io.BytesIO(f.read()))
                        img_size = im.size
                sample_txt = ""
                if txt_names:
                    sample_txt = zf.read(txt_names[0]).decode("utf-8", errors="ignore")[:600]
                re10k_samples.append({
                    "zip": zf_name,
                    "n_files": len(names),
                    "n_imgs": len(img_names),
                    "sample_names": names[:8],
                    "img_size": img_size,
                    "sample_txt": sample_txt,
                })
        res["re10k_abs_cam"] = re10k_samples
    except Exception as e:
        res["re10k_abs_cam"] = f"ERR: {e}"

    # 3. Also check weiweihaiyong/RealEstate10K_video and Hualingchu/RealEstate10K_test file lists
    for repo in ["weiweihaiyong/RealEstate10K_video", "Hualingchu/RealEstate10K_test", "VLyb/MindCube-TinyBench"]:
        try:
            info = api.dataset_info(repo)
            files = [s.rfilename for s in (info.siblings or [])]
            res[repo] = {"n_files": len(files), "sample": files[:10]}
        except Exception as e:
            res[repo] = f"ERR: {e}"

    return res


@app.local_entrypoint()
def main(mode: str = "inspect"):
    out_dir = Path(__file__).resolve().parent / "outputs" / "act8_wide_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "audit":
        res = audit_candidates.remote()
        (out_dir / "audit_candidates.json").write_text(json.dumps(res, indent=2))
    else:
        res = inspect_re10k_and_mindcube.remote()
        (out_dir / "inspect_sources.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
