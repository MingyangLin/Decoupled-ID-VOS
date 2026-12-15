# Reproducing the OVIS experiments

Run commands from the repository root. Both experiments use the same [133 video IDs](../configs/ovis_splits.json). Complete steps 1–2 once, then choose the protocol you want to reproduce.

| Protocol | Sampling and matching | Working directory | Reference tables |
| --- | --- | --- | --- |
| [Experiment A](#3-lock-the-event-manifest) | One category per event. Follow steps 3–5. | `runs/ovis/A/` | [A metrics](../results/ovis/A/metrics.csv) |
| [Experiment B](#experiment-b) | All visible instances in a single assignment. Run B directly after step 2. | `runs/ovis/B/` | [B metrics](../results/ovis/B/metrics.csv) |

Keep each `events.json` with its own `descriptors.pt`. With a verified pair, skip to [A evaluation](#run-experiment-a) or [B evaluation](#evaluate-experiment-b). To draw the figures from the reference tables alone, go to [Regenerate the figures](#regenerate-the-figures).

The repository keeps [A](../results/ovis/A/) and [B](../results/ovis/B/) in the same layout. Each directory contains six aggregate CSVs, `settings.json` and `figures/`. The `runs/` directories are local. In an older checkout, A's files may be one level higher. You can pass their existing paths directly if the manifest and cache fingerprints match.

```text
results/ovis/                 runs/ovis/
├── A/                        ├── A/
│   ├── *.csv                 │   ├── events.json
│   ├── settings.json         │   ├── descriptors.pt
│   └── figures/              │   ├── report/
└── B/                        │   ├── supplementary_pairs.csv
    ├── *.csv                 │   └── figures/
    ├── settings.json         └── B/  (same layout as A)
    └── figures/
```

## 1. Install the dependencies and check the GPU

### Linux GPU setup

The reference run used Python 3.12.3 and the CUDA 12.8 builds of PyTorch and torchvision on an NVIDIA GPU. From the repository root, install the editable project, OpenCLIP and plotting tools with the [reference requirements](../requirements.txt). If the environment is already active, run only the install command. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv venv --python 3.12.3 --seed --prompt div .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

With `--prompt div`, the default Bash prompt starts with `(div)` after activation. `.venv` is the environment directory. To use a different location, pass it to `uv venv` and activate the script under that directory. To move an existing environment, create a fresh one at the new path and rerun the install command. [Python virtual environments](https://docs.python.org/3.12/library/venv.html#how-venvs-work)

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

Steps 3–5 reproduce Experiment A.

Run `plan` once. If `runs/ovis/A/events.json` already exists, check its digest below before reusing it.

```bash
python -m decoupled_id plan --experiment A \
  --annotations .local-assets/ovis/annotations_train.json \
  --dev 3 --cal 30 --test 100 --per-stratum 3 \
  --min-cal-new 30 --min-test-competing 40 --gaps 1 5 15 --seed 2026 \
  --out runs/ovis/A/events.json
```

The planner samples up to three eligible prefixes per video, category and gap. It assigns entire videos to development, calibration and test, reserving at least 30 new-candidate appearances in calibration and 40 test videos with same-class competition. One gap step is one annotation interval. The manifest also counts eligible 30-step windows for reference. Only 1-, 5- and 15-step events enter this replay.

The reference split contains **45 / 432 / 1,224** development, calibration and test events. The canonical event-manifest SHA-256 is `fc86f036a9a8431101204cb09f89904c63c0642008320abcb9bd126fddf1baaa`. The code hashes sorted, compact JSON. Whitespace in the saved copy may differ.

```bash
python -c "import json; from pathlib import Path; from decoupled_id.data import plan_digest; print(plan_digest(json.loads(Path('runs/ovis/A/events.json').read_bytes())))"
```

## 4. Extract frozen descriptors and replay the test

### Cache the observations

The cache stores every visible instance in each required frame. The evaluator selects the historical IDs at replay time. The reference extraction batched 32 images with 12 CPU workers and wrote resumable shards of up to eight videos.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
python tools/cache_as_ready.py \
  --annotations .local-assets/ovis/annotations_train.json \
  --frames .local-assets/ovis/train --plan runs/ovis/A/events.json \
  --weights .local-assets/ViT-L-14.pt --device cuda --batch-size 32 --workers 12 \
  --shard-videos 8 --parts-dir runs/ovis/A/shards --out runs/ovis/A/descriptors.pt
```

The sharded extractor verifies frame availability, dimensions, annotation and plan fingerprints, checkpoint identity and shard coverage. Resume an interrupted extraction with the same arguments and inputs. The standalone `python -m decoupled_id cache --help` entry point uses the same feature code for a single pass.

The reference encoder used 224 × 224 letterboxed inputs, a 16 × 16 patch grid, and the final post-layer-norm visual features before projection. CUDA used BF16, with the pooled descriptors stored in float32. Expect **8,404 frames**, **41,834 masks**, **0 missing appearance** and **58 missing environment descriptors**. A GPU without BF16 support uses FP16. Different arithmetic, library versions or batch shapes can affect scores near a decision threshold.

### Run Experiment A

Use the manifest and cache from the same run. Choose a new or empty report directory. The command explicitly selects the default, `--experiment A`.

```bash
python -m decoupled_id evaluate --experiment A \
  --plan runs/ovis/A/events.json --cache runs/ovis/A/descriptors.pt \
  --bootstrap 1000 --seed 2026 --out runs/ovis/A/report
```

For a single extraction and evaluation command, append `--evaluate-out runs/ovis/A/report --experiment A` to the `cache_as_ready.py` command above. It runs the evaluation after merging the shards. Skip the separate `evaluate` command in that case.

For each group, the evaluator selects its recovery threshold and top-score margin on the calibration videos under a 10% empirical new-to-old claim cap. It then selects a new-ID threshold under a 10% old-to-new error cap. Note that greedy video selection for `min_cal_new=30` concentrates 34 of the 66 calibration new-candidate appearances in a single video (`video_id=273`, and 46/66 across two videos), so single-point calibrated thresholds should be interpreted alongside the published counts and intervals. The test replay uses these locked thresholds and 1,000 paired video bootstrap draws. See the measured settings for group thresholds and structural parameters. [Reference settings](../results/ovis/A/settings.json)

## 5. Check the outputs

Check the experiment label and event counts in the new report before comparing metrics.

```bash
python -c "import json; from pathlib import Path; r = json.loads(Path('runs/ovis/A/report/summary.json').read_bytes()); print(r['experiment'], r['split_events'])"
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

The run writes operating points and calibration sweeps to `runs/ovis/A/report/calibration.json`, outcome counts and intervals to `metrics.csv`, geometry score quantiles by gap and age to `geometry.csv`, and the planned comparisons to `paired.csv`. Compare the split, input fingerprints and calibration settings first if the aggregate rows differ. Pair rows by stratum, metric and group or comparison. [Reference metrics](../results/ovis/A/metrics.csv) · [Reference geometry quantiles](../results/ovis/A/geometry.csv) · [Reference paired contrasts](../results/ovis/A/paired.csv)

The supplementary fixed-versus-appearance and decay-versus-appearance contrasts reuse the locked decisions. Rebuild them from the generated candidate table and event manifest. [Reference supplementary contrasts](../results/ovis/A/supplementary_pairs.csv)

```bash
python tools/supplementary_pairs.py \
  --plan runs/ovis/A/events.json --candidates runs/ovis/A/report/candidates.csv \
  --out runs/ovis/A/supplementary_pairs.csv
```

### Supplementary analyses for Experiment A

The standard `evaluate --experiment A` command also writes [sensitivity.csv](../results/ovis/A/sensitivity.csv) and [sensitivity_pairs.csv](../results/ovis/A/sensitivity_pairs.csv) in the report directory. Both analyses reuse the locked test decisions. They are exploratory and leave `metrics.csv` and the prespecified contrasts in `paired.csv` unchanged.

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
  --plan runs/ovis/A/events.json --candidates runs/ovis/A/report/candidates.csv \
  --bootstrap 1000 --seed 2026 --out runs/ovis/A/report
```

## Experiment B

Experiment B uses whole-frame observations without category labels. Start with the [environment](#1-install-the-dependencies-and-check-the-gpu) and [inputs](#2-prepare-the-inputs) above. The [video lists](../configs/ovis_splits.json) match the published A split. B needs neither an A run nor its cache.

### Sample whole-frame events

```bash
python -m decoupled_id plan --experiment B \
  --annotations .local-assets/ovis/annotations_train.json \
  --splits-from configs/ovis_splits.json --per-stratum 3 \
  --gaps 1 5 15 --seed 2026 --out runs/ovis/B/events.json
```

The [B planner](../decoupled_id/B/sampling.py) samples without replacement within each video and gap. At least one instance must be visible at the cutoff. The query must be in range and may be empty. One event covers all tracks observed up to the cutoff and all visible masks at the query. A returning ID can have been absent at the cutoff. The planner never changes video membership to meet quotas. To reuse another locked split, pass a JSON file with a `splits` object containing disjoint `dev`, `cal` and `test` video lists. Only these lists are used.

| Split | Videos | Events | Returning masks | New masks |
| --- | ---: | ---: | ---: | ---: |
| Development | 3 | 27 | 96 | 4 |
| Calibration | 30 | 270 | 1,360 | 70 |
| Test | 100 | 900 | 3,915 | 73 |

With the reference inputs and seed, the canonical B manifest digest is `04796dc005fa3474e37a738357f2cc48d836b669f86068b673e1a88a6375e39b`. The annotation checksum covers all original file bytes, including unused fields. Check the manifest digest and video assignment before extraction.

```bash
python -c "import json; from pathlib import Path; from decoupled_id.data import plan_digest; p = json.loads(Path('runs/ovis/B/events.json').read_bytes()); assert p['splits'] == json.loads(Path('configs/ovis_splits.json').read_bytes())['splits']; print(plan_digest(p))"
```

### Extract B descriptors

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
python tools/cache_as_ready.py --experiment B \
  --annotations .local-assets/ovis/annotations_train.json \
  --frames .local-assets/ovis/train --plan runs/ovis/B/events.json \
  --weights .local-assets/ViT-L-14.pt --device cuda --batch-size 16 --workers 4 \
  --shard-videos 32 --parts-dir runs/ovis/B/shards --out runs/ovis/B/descriptors.pt
```

The reference run covers 8,193 distinct frames and 40,608 instance masks. Each background ring excludes all visible instance masks and the padding, so A's same-category cache is incompatible. All 40,608 masks yielded appearance descriptors. For 222 masks (0.55%), the context descriptor was unavailable. Each track retains its last valid context. When a pair has no context score, both fusion methods normalize over the remaining available terms.

The single-pass `python -m decoupled_id cache --experiment B` command uses the same inputs without `--shard-videos` or `--parts-dir`. Use fresh output paths. Resume an interrupted sharded extraction with the same command.

The reference extraction uses CUDA BF16. For close numerical comparisons, keep the batch size, video grouping and frame order fixed. The merged cache is sufficient for evaluation. The files in `runs/ovis/B/shards/` are only needed to resume an incomplete extraction.

### Evaluate Experiment B

```bash
python -m decoupled_id evaluate --experiment B \
  --plan runs/ovis/B/events.json --cache runs/ovis/B/descriptors.pt \
  --bootstrap 1000 --seed 2026 --out runs/ovis/B/report
```

B recalibrates all six methods on its own calibration events. For each test event, every method compares the full set of anonymous masks to the frozen per-ID records in a single score matrix. The event key is `(video_id, t0, tq)`. The candidate key adds `group` and `truth_id`. Check for `"experiment": "B"` in both `calibration.json` and `summary.json` and `ok` for each method. With all six methods calibrated, expect 23,928 candidate rows. The test events differ from A's, so comparisons between methods are paired **within B**. Each run computes the same descriptive summaries from its own decisions.

```bash
python tools/supplementary_pairs.py \
  --plan runs/ovis/B/events.json --candidates runs/ovis/B/report/candidates.csv \
  --out runs/ovis/B/supplementary_pairs.csv
python tools/plot_results.py --metrics runs/ovis/B/report/metrics.csv --out runs/ovis/B/figures
```

Compare the run against [B settings](../results/ovis/B/settings.json) and [B metrics](../results/ovis/B/metrics.csv). Each gap contributes 300 test events. In method order `iou / last / fifo / diversity / fixed / decay`, correct recoveries are **2,431 / 1,671 / 2,133 / 1,797 / 2,373 / 2,224** out of 3,915. Use [paired differences](../results/ovis/B/paired.csv) for the planned comparisons and [supplementary differences](../results/ovis/B/supplementary_pairs.csv) for fusion versus diversity. The first table uses fractions and the second uses percentage points. [Geometry quantiles](../results/ovis/B/geometry.csv) and the [displacement figure](../results/ovis/B/figures/displacement.svg) describe the motion subsets.

### Check the 15-step counts

The overall displacement rows pool all gaps. To reproduce the 15-step breakdown in the README, filter B's frozen decisions to returning objects at that gap. This requires only the local candidate CSV.

```bash
python - <<'PY'
import csv
from collections import Counter

counts = Counter()
with open("runs/ovis/B/report/candidates.csv", newline="") as stream:
    for row in csv.DictReader(stream):
        if row["gap"] == "15" and row["is_old"] == "True":
            large = float(row["relative_displacement"]) >= 1
            counts[row["group"], large, row["outcome"]] += 1
for group in ("iou", "fixed"):
    print(group, counts[group, False, "C"], counts[group, True, "C"])
PY
```

The two columns count correct recoveries below one previous-box diagonal and at or above it. Expect `iou 415 0` and `fixed 507 13`. There were 1,020 returns in the first group and 257 in the second.

### Check the paired estimates

For the exploratory fixed-minus-IoU interval, select `all`, `candidate_micro`, `recovery` and `fixed-iou` in [B's paired table](../results/ovis/B/sensitivity_pairs.csv). The point estimate and interval are stored as fractions. Multiplying by 100 gives −1.48 percentage points [−3.69, +0.57]. These statistics use the existing 900 events, fixed thresholds and 1,000 video resamples. [Per-method estimates](../results/ovis/B/sensitivity.csv) use the same outcomes.

If you already have the earlier B report without these two tables, run the following command once. It checks the B event schema and the report fingerprint when `summary.json` is present. It leaves the original decisions intact and refuses to overwrite existing tables.

```bash
python -m decoupled_id.B.sensitivity \
  --plan runs/ovis/B/events.json --candidates runs/ovis/B/report/candidates.csv \
  --bootstrap 1000 --seed 2026 --out runs/ovis/B/report
```

## Regenerate the figures

Matplotlib is included in the reference environment. To draw figures from the two sets of reference tables without a GPU, run the following commands. The default output directory is `figures/` beside the supplied metrics file. Use `--out` to keep the reference figures intact.

```bash
python tools/plot_results.py --metrics results/ovis/A/metrics.csv --out runs/ovis/A/figures
python tools/plot_results.py --metrics results/ovis/B/metrics.csv --out runs/ovis/B/figures
```

To plot your own run, replace the input path with `runs/ovis/A/report/metrics.csv` or `runs/ovis/B/report/metrics.csv`. Each run produces the three primary figures and a three-rule table sheet for decisions, gaps and displacement ([A](../results/ovis/A/figures/tables.svg) · [B](../results/ovis/B/figures/tables.svg)). When both sensitivity tables are beside `metrics.csv`, the plotting tool also renders `aggregation.svg` and `object_count.svg` from the same frozen decisions. If the tables are elsewhere, use `--sensitivity-dir PATH` with the matching report. With no arguments the tool uses A's reference metrics and writes beside them.

Keep raw frames, model weights, event manifests, descriptors and individual decisions local. The reference directories contain aggregate statistics, experiment settings and plots.
