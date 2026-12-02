"""One bounded external experiment per invocation. No test benchmark in this job."""
from pathlib import Path
import modal

BASE = Path(__file__).resolve().parent
app = modal.App("mmml-ref-davis-grounding")
volume = modal.Volume.from_name("mmml-idea5-davis", create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11").apt_install("unzip","curl")
         .pip_install("torch==2.8.0","torchvision==0.23.0","transformers==4.57.3",
                      "accelerate==1.11.0","Pillow","numpy<3","pyarrow")
         .env({"HF_HOME":"/work/hf","PYTHONPATH":"/experiment"})
         .add_local_dir(BASE,remote_path="/experiment",ignore=["local","__pycache__",".pytest_cache"]))


@app.function(image=image, volumes={"/work":volume}, timeout=3600, cpu=2, memory=4096, retries=0)
def prepare():
    import sys, subprocess
    sys.path.insert(0,"/experiment")
    from experiment import run
    # Keep all downloaded data on the persistent volume.
    from shutil import copyfile
    copyfile("/experiment/fetch.sh","/work/fetch.sh")
    subprocess.run(["sh","/work/fetch.sh"], check=True)
    result = run("audit",Path("/work/local/data"),Path("/work/local/run"),"cpu")
    volume.commit()
    return result


def stage(name):
    import sys
    sys.path.insert(0,"/experiment")
    from experiment import run
    result = run(name,Path("/work/local/data"),Path("/work/local/run"),"cuda")
    volume.commit()
    return result


@app.function(image=image, gpu="L40S", volumes={"/work":volume}, timeout=1800,
              cpu=2, memory=16384, retries=0)
def pilot():
    return stage("pilot")


@app.function(image=image, gpu="L40S", volumes={"/work":volume}, timeout=1800,
              cpu=2, memory=16384, retries=0)
def reader_diagnostic():
    """Word-only reread of the frozen pilot. Does not fit or load MMSI."""
    import sys
    sys.path.insert(0, "/experiment")
    from reader_diagnostic import run
    result = run(Path("/work/local/data"), Path("/work/local/run"), "cuda")
    volume.commit()
    def brief(block):
        return {k: v for k, v in block.items() if k != "items"}
    shown = {k: brief(v) if k in ("primary", "confirmation") else v for k, v in result.items()}
    return shown


@app.function(image=image, gpu="L40S", volumes={"/work":volume}, timeout=14400,
              cpu=2, memory=16384, retries=0)
def word_fit_validate():
    """Amended word-only fit and one official validation. Does not load MMSI."""
    import sys
    sys.path.insert(0, "/experiment")
    from word_experiment import execute
    result = execute(Path("/work/local/data"), Path("/work/local/run"), Path("/work/local/run_word_x_v1"), "cuda", volume.commit)
    volume.commit()
    return result


@app.function(image=image, gpu="L40S", volumes={"/work":volume}, timeout=14400,
              cpu=2, memory=16384, retries=0)
def external():
    stage("fit")
    return stage("validate")


@app.function(image=image, gpu="L40S", volumes={"/work":volume}, timeout=5400,
              cpu=2, memory=16384, retries=0)
def test_transfer():
    import sys
    import json
    sys.path.insert(0,"/experiment")
    from transfer import evaluate
    out = Path("/work/local/run")
    evaluate(Path("/work/MMSI_Bench.parquet"), Path("/work/local/data"),out,"cuda")
    volume.commit()
    return json.loads((out/"transfer/summary.json").read_text())


@app.local_entrypoint()
def main(mmsi: str = ""):
    result = prepare.remote()
    print(result)
    if result['passed']:
        result = pilot.remote()
        print(result)
        if result['passed']:
            result = external.remote()
            print(result)
            if result["passed"] and mmsi:
                with volume.batch_upload(force=True) as upload:
                    upload.put_file(mmsi, "/MMSI_Bench.parquet")
                print(test_transfer.remote())
