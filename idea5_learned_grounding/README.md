# Two-frame referred-object grounding

The experiment fits three scalar parameters to combine a phrase-conditioned mask with visual similarity to the named object in frame one. The protocol, hypotheses and numerical decision thresholds are in [PROPOSAL.md](PROPOSAL.md).

## Run

From this directory, the following command retrieves DAVIS on a Modal CPU worker, audits the joins, runs the Qwen oracle pilot, fits the heads and evaluates them if the preceding gates pass. Supplying the project-pinned parquet enables the final one-shot test after external validation succeeds.

```sh
modal run modal_run.py --mmsi ../data/MMSI_Bench.parquet
```

The GPU timeouts for a single invocation total at most six L40S hours (30 minutes pilot, four hours fit and validation, 90 minutes transfer). Automatic job retries are disabled. Outputs live under `local/run` in the Modal volume `mmml-idea5-davis`. Use `modal volume get mmml-idea5-davis /local/run ./local` to retrieve them. A new invocation can incur additional charges. Check the last completed stage and remaining budget before retrying.

For an existing CUDA environment with the dependencies in [modal_run.py](modal_run.py), the same stages run locally. Start with the CPU audit and inspect `local/run/audit_pairs.jpg` for RGB/mask alignment. Pilot, fit and validate reuse the same manifest, frozen source hashes and resolved model revisions.

```sh
./fetch.sh
python experiment.py audit
python experiment.py pilot
python experiment.py fit
python experiment.py validate
python transfer.py ../data/MMSI_Bench.parquet
```

The data reader expects the original DAVIS `ImageSets/2017`, `JPEGImages/480p`, `Annotations/480p` and both first-frame expression files under `local/data`. Existing extracted archives also work. Image download sources are the [DAVIS release](https://davischallenge.org/davis2017/code.html) and [referring-expression release](https://www.mpi-inf.mpg.de/departments/computer-vision-and-machine-learning/research/video-segmentation/video-object-segmentation-with-language-referring-expressions/).

## Results and verification

- `audit.json` records sample yield and class support by video. `pilot.json` records paired raw and gold-coordinate answers.
- `validation.json` contains the decision, per-arm QA and mask scores, paired video-bootstrap intervals, wrong-source mask differences, and counts of both answers correct when changing the referent changes the gold answer. `predictions.json` includes arithmetic displacement readouts.
- `transfer/summary.json` contains all eligible results and the subset without exact image overlap with development or training. Transfer predictions are written before loading reference answers.
- `OMP_NUM_THREADS=1 python -m unittest discover -v` runs entirely on generated images with fixture models. These tests check plumbing, thresholds and identity interventions. They provide no pretrained performance estimates.
