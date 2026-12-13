# Reproducing Experiment A · Category-guided ID recovery on OVIS

Run the commands from the repository root. In [Experiment A](../decoupled_id/A/history.py), each query mask can recover only an ID previously observed in the same video and category. The published tables and figures report this experiment.

If you already have the verified event manifest and its descriptor cache, go to [Run Experiment A](#run-experiment-a). To redraw the published figures from the aggregate CSV alone, go to [Regenerate the figures](#regenerate-the-figures).

## 1. Install the dependencies and check the GPU

### Linux GPU setup

The reference run used Python 3.12.3 and the CUDA 12.8 builds of PyTorch and torchvision on an NVIDIA GPU. From the repository root, install the editable project, OpenCLIP and plotting tools with the [reference requirements](../requirements.txt). If the environment is already active, run only the install command. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv venv --python 3.12.3 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

`.venv` is the environment directory. To use a different location, pass it to `uv venv` and activate the script under that directory. To move an existing environment, create a fresh one at the new path and rerun the install command. [Python virtual environments](https://docs.python.org/3.12/library/venv.html#how-venvs-work)

The same requirements file works with `python -m pip install -r requirements.txt` in an environment with pip.

### Check the GPU

Import OpenCLIP and run a tensor operation on the first visible NVIDIA GPU.

```bash
python -c "import open_clip, torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)); print(torch.ones(1, device='cuda:0').sum().item())"
```

With the reference packages, the first line shows `2.8.0+cu128`, `12.8` and your GPU name. The second line prints `1.0` after the computation finishes. Then prepare the OVIS inputs below.

## 2. Prepare the inputs

Download these three files. All video splits in the pilot come from **OVIS train**.

| File | Size |
| --- | ---: |
| [annotations_train.json](https://drive.google.com/file/d/1gIPS-LGJLNhWc4_QGBTGAcSDMtVOaixk/view?usp=drivesdk) | 276.57 MB |
| [train.zip](https://drive.google.com/file/d/11DPalTyrI2OdrDai7pG45gn3W10P1XO5/view?usp=drivesdk) | 9.77 GB |
| [ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) | 932.77 MB |

```text
Decoupled-ID-VOS/
└── .local-assets/
    ├── ViT-L-14.pt
    └── ovis/
        ├── annotations_train.json
        ├── train.zip
        └── train/                  # extracted frames
            └── <video directory>/
                └── <frame file>.jpg
```

Run this check from the repository root. Once all three files report `OK`, extract `train.zip` so the frames follow the layout above.

```bash
sha256sum -c <<'EOF'
1ccf36821df2f2794428f4684dc56ac33f75919172b19e7d3875a64ffad48c38  .local-assets/ovis/annotations_train.json
7f96d610db02ec28e8b547c291012114d7999ceaef8f455d3f05bc18c11f28f2  .local-assets/ovis/train.zip
b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836  .local-assets/ViT-L-14.pt
EOF
```

## 3. Lock the event manifest

Run `plan` once. If `runs/ovis/events.json` already exists, check its digest below before reusing it.

```bash
python -m decoupled_id plan \
  --annotations .local-assets/ovis/annotations_train.json \
  --dev 3 --cal 30 --test 100 --per-stratum 3 \
  --min-cal-new 30 --min-test-competing 40 --gaps 1 5 15 --seed 2026 \
  --out runs/ovis/events.json
```

The planner samples up to three eligible prefixes per video, category and gap. It assigns entire videos to development, calibration and test, reserving at least 30 new-candidate appearances in calibration and 40 test videos with same-class competition. One gap step is one annotation interval. The manifest also counts eligible 30-step windows for reference. Only 1-, 5- and 15-step events enter this replay.

The reference split contains **45 / 432 / 1,224** development, calibration and test events. The canonical event-manifest SHA-256 is `fc86f036a9a8431101204cb09f89904c63c0642008320abcb9bd126fddf1baaa`. The code hashes sorted, compact JSON. Whitespace in the saved copy may differ.

```bash
python -c "import json; from pathlib import Path; from decoupled_id.data import plan_digest; print(plan_digest(json.loads(Path('runs/ovis/events.json').read_bytes())))"
```

## 4. Extract frozen descriptors and replay the test

### Cache the observations

The cache stores every visible instance in each required frame. The evaluator selects the historical IDs at replay time. The reference extraction batched 32 images with 12 CPU workers and wrote resumable shards of up to eight videos.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
python tools/cache_as_ready.py \
  --annotations .local-assets/ovis/annotations_train.json \
  --frames .local-assets/ovis/train --plan runs/ovis/events.json \
  --weights .local-assets/ViT-L-14.pt --device cuda --batch-size 32 --workers 12 \
  --shard-videos 8 --parts-dir runs/ovis/shards --out runs/ovis/descriptors.pt
```

The sharded extractor verifies frame availability, dimensions, annotation and plan fingerprints, checkpoint identity and shard coverage. Resume an interrupted extraction with the same arguments and inputs. The standalone `python -m decoupled_id cache --help` entry point uses the same feature code for a single pass.

The reference encoder used 224 × 224 letterboxed inputs, a 16 × 16 patch grid, and the final post-layer-norm visual features before projection. CUDA used BF16, with the pooled descriptors stored in float32. Expect **8,404 frames**, **41,834 masks**, **0 missing appearance** and **58 missing environment descriptors**. A GPU without BF16 support uses FP16. Different arithmetic, library versions or batch shapes can affect scores near a decision threshold.

### Run Experiment A

Use the manifest and cache from the same run. Choose a new or empty report directory. The command explicitly selects the default, `--experiment A`.

```bash
python -m decoupled_id evaluate --experiment A \
  --plan runs/ovis/events.json --cache runs/ovis/descriptors.pt \
  --bootstrap 1000 --seed 2026 --out runs/ovis/report
```

For a single extraction and evaluation command, append `--evaluate-out runs/ovis/report --experiment A` to the `cache_as_ready.py` command above. It runs the evaluation after merging the shards. Skip the separate `evaluate` command in that case.

For each group, the evaluator selects its recovery threshold and top-score margin on the calibration videos under a 10% empirical new-to-old claim cap. It then selects a new-ID threshold under a 10% old-to-new error cap. Note that greedy video selection for `min_cal_new=30` concentrates 34 of the 66 calibration new-candidate appearances in a single video (`video_id=273`, and 46/66 across two videos), so single-point calibrated thresholds should be interpreted alongside the published counts and intervals. The test replay uses these locked thresholds and 1,000 paired video bootstrap draws. See the measured settings for group thresholds and structural parameters. [Reference settings](../results/ovis/settings.json)

## 5. Check the outputs

Check the experiment label and event counts in the new report before comparing metrics.

```bash
python -c "import json; from pathlib import Path; r = json.loads(Path('runs/ovis/report/summary.json').read_bytes()); print(r['experiment'], r['split_events'])"
```

| Check | Experiment A reference |
| --- | --- |
| `experiment` in the new `summary.json` and `calibration.json` | `A` |
| `split_events` in `summary.json` | `dev=45`, `cal=432`, `test=1224` |
| Calibration status | `ok` for each of the six groups |
| Test events at gaps 1 / 5 / 15 | 409 / 409 / 406 |
| Returning-old / genuinely new candidate appearances | 3,940 / 62 |
| Candidate decisions across six groups | 24,012 |
| Correct old-ID recoveries, in group order `iou / last / fifo / diversity / fixed / decay` | 2,116 / 1,651 / 1,791 / 1,754 / 2,428 / 1,917 |
| Aggregate rows in `metrics.csv` / `paired.csv` | 1,134 / 378 |

The run writes operating points and calibration sweeps to `runs/ovis/report/calibration.json`, outcome counts and intervals to `metrics.csv`, geometry score quantiles by gap and age to `geometry.csv`, and the planned comparisons to `paired.csv`. Compare the split, input fingerprints and calibration settings first if the aggregate rows differ. Pair rows by stratum, metric and group or comparison. [Reference metrics](../results/ovis/metrics.csv) · [Reference geometry quantiles](../results/ovis/geometry.csv) · [Reference paired contrasts](../results/ovis/paired.csv)

The supplementary fixed-versus-appearance and decay-versus-appearance contrasts reuse the locked decisions. Rebuild them from the generated candidate table and event manifest. [Reference supplementary contrasts](../results/ovis/supplementary_pairs.csv)

```bash
python tools/supplementary_pairs.py \
  --plan runs/ovis/events.json --candidates runs/ovis/report/candidates.csv \
  --out runs/ovis/supplementary_pairs.csv
```

### Supplementary analyses for Experiment A

The standard `evaluate --experiment A` command also writes [sensitivity.csv](../results/ovis/sensitivity.csv) and [sensitivity_pairs.csv](../results/ovis/sensitivity_pairs.csv) in the report directory. Both analyses reuse the locked test decisions. They are exploratory and leave `metrics.csv` and the prespecified contrasts in `paired.csv` unchanged.

**A1 · Aggregation.** Select `stratum=all` and the desired `metric`. In `candidate_micro`, sum the numerators and denominators before division. In `event_macro`, average the ratios of eligible events. In `video_macro`, pool candidates within each video, then average the eligible video ratios. Exclude a unit when its denominator is zero. The count in `units` is the denominator for the selected average. Rates and paired differences are stored as fractions. Multiply by 100 for percentages and percentage points, respectively.

| Metric | Candidate units | Event units | Video units |
| --- | ---: | ---: | ---: |
| Recovery, coverage and wrong existing ID | 3,940 | 1,178 | 100 |
| New-object claims and registrations | 62 | 58 | 27 |

**A2 · Returning objects per event.** Select `old_count=1-2`, `old_count=3-5` or `old_count=6+`. Group each event by the number of same-category query masks with a true ID in the frozen history. The strata exclude the 45 empty queries and one query with new objects only. They contain 537 / 467 / 174 events and 904 / 1,775 / 1,261 returns. These rows report candidate micro for the seven return metrics. The last bin is open-ended and contains up to 13 returns in this run.

For both analyses, resample whole test videos with replacement, keeping the same draws across methods and weightings. Each draw recomputes the selected average. For a contrast such as `fixed-diversity`, subtract the second estimate from the first within each draw. The interval uses the 2.5th and 97.5th percentiles. The `videos` column counts the 100 resampled source videos. See `eligible_videos` for the videos that contribute to each rate. With six calibrated methods, expect 288 metric rows and 336 paired rows. The overall analysis reports nine metrics under all three weightings. The count analysis reports seven metrics for each of three bins. Each metric and weighting has seven paired contrasts. As a check, `fixed` recovery is 61.62% / 62.78% / 61.60% in candidate, event and video order. Its gains over `diversity` in the three count bins are 6.86 / 17.80 / 23.47 percentage points.

**Reusing an earlier Experiment A report.** If the two tables are missing and you have the matching plan and six-method candidate file, run this from the repository root. It needs neither the descriptor cache nor a GPU. The command checks candidate alignment and refuses to overwrite existing supplementary tables. The public aggregate metrics alone cannot reconstruct individual events.

```bash
python -m decoupled_id.A.sensitivity \
  --plan runs/ovis/events.json --candidates runs/ovis/report/candidates.csv \
  --bootstrap 1000 --seed 2026 --out runs/ovis/report
```

## Regenerate the figures

The reference environment includes Matplotlib. To redraw the figures alone, install Matplotlib 3.7 or newer (`python -m pip install "matplotlib>=3.7"`). The first command uses the published tables. The second uses your own report and writes to a separate directory.

```bash
python tools/plot_results.py
python tools/plot_results.py --metrics runs/ovis/report/metrics.csv --out runs/ovis/figures
```

With both supplementary tables beside `metrics.csv`, either command draws five SVGs, including [aggregation.svg](../results/ovis/figures/aggregation.svg) and [object_count.svg](../results/ovis/figures/object_count.svg). To load the two tables from another directory, pass `--sensitivity-dir PATH` to the plotting script. A report containing only the original tables still produces the three primary figures.

The figures report return-frame decisions under ground-truth identity histories and category-matched mask candidates. Raw frames, annotations, model weights and per-instance caches remain local inputs and outputs of the reproduction procedure.

<!--
## Experiment B · Category-agnostic ID recovery (planned)

Reuse the same events and descriptors. The [history filter](../decoupled_id/B/history.py) admits every ID observed in the video through the event's history cutoff. Query masks, their shuffle order and the cached descriptors stay fixed. This comparison isolates the history filter. Matching every mask in a frame jointly would require a different query protocol.

Use a separate output directory and rerun calibration on the same calibration videos.

```bash
python -m decoupled_id evaluate --experiment B \
  --plan runs/ovis/events.json --cache runs/ovis/descriptors.pt \
  --bootstrap 1000 --seed 2026 --out runs/ovis/B/report
```

For a fresh extraction with automatic evaluation, use `--evaluate-out runs/ovis/B/report --experiment B` on the cache command instead. Verify that both report JSON files identify experiment `B` and that the split counts match A. B has no published reference scores. Pair decisions by method, video, category, history cutoff, query step and ground-truth track ID, since row order can differ.

```bash
python tools/supplementary_pairs.py \
  --plan runs/ovis/events.json --candidates runs/ovis/B/report/candidates.csv \
  --out runs/ovis/B/supplementary_pairs.csv
python tools/plot_results.py --metrics runs/ovis/B/report/metrics.csv --out runs/ovis/B/figures
```
-->
