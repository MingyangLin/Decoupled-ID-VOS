# Reproducing the OVIS probe

Run the commands below from the repository root. The CPU smoke test generates its own clips. The benchmark replay uses the original OVIS training annotations, training frames and an OpenAI checkpoint. To redraw the published figures from the aggregate CSV alone, jump to [Regenerate the figures](#regenerate-the-figures).

## 1. Set up Python and check the pipeline

Use Python 3.10 or newer in a virtual environment. The reference run used Python 3.12.3. The commands below use Bash. On Windows, activate a virtual environment with `.venv\Scripts\Activate.ps1` in PowerShell and run each multiline command as one line.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
python -m decoupled_id smoke --out runs/smoke
```

`smoke` exercises planning, feature extraction, threshold calibration and six-way replay on eight generated clips using CPU RGB patch descriptors. It checks exact recovery of a unique stationary target, abstention for zero overlap and ties, and one-to-one assignment when two candidates seek the same old ID. Its results go to `runs/smoke/results/`. Choose a fresh output directory for another run.

For benchmark extraction with the pins below, use a Python 3.12 environment. These versions match the reference run on Linux with CUDA 12.8 and BF16 support. The scoring and bootstrap stages run on the CPU. [PyTorch installation matrix](https://pytorch.org/get-started/previous-versions/) · [OpenCLIP](https://github.com/mlfoundations/open_clip)

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e ".[openclip,plots,test]" numpy==2.3.2 scipy==1.18.1 Pillow==11.3.0 pycocotools==2.0.11 timm==1.0.31
```

## 2. Prepare the inputs

Download the **training** frames and original `annotations_train.json` from the OVIS authors. Keep the frame names, sizes and ordering from `videos[].file_names`. Download the `ViT-L/14` checkpoint listed by OpenAI. The loader recognizes the verified checkpoint and strictly loads its visual weights into OpenCLIP's `ViT-L-14-quickgelu` model. [OVIS authors’ dataset downloads](https://songbai.site/datasets/) · [OpenAI checkpoint registry](https://github.com/openai/CLIP/blob/main/clip/clip.py)

```text
.local-assets/
├── ViT-L-14.pt
└── ovis/
    ├── annotations_train.json
    └── train/
        └── <video directory>/<frame file>
```

| Input | Reference SHA-256 |
| --- | --- |
| Original annotation JSON bytes | `1ccf36821df2f2794428f4684dc56ac33f75919172b19e7d3875a64ffad48c38` |
| OpenAI ViT-L/14 checkpoint bytes | `b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836` |

## 3. Lock the event manifest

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

The reference extraction batched 32 images with 12 CPU workers and wrote resumable shards of up to eight videos. The commands assume the frames are already available. Leave `runs/ovis/report` new or empty.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=4
python tools/cache_as_ready.py \
  --annotations .local-assets/ovis/annotations_train.json \
  --frames .local-assets/ovis/train --plan runs/ovis/events.json \
  --weights .local-assets/ViT-L-14.pt --device cuda --batch-size 32 --workers 12 \
  --shard-videos 8 --parts-dir runs/ovis/shards --out runs/ovis/descriptors.pt
python -m decoupled_id evaluate \
  --plan runs/ovis/events.json --cache runs/ovis/descriptors.pt \
  --bootstrap 1000 --seed 2026 --out runs/ovis/report
```

The sharded extractor verifies frame availability, dimensions, annotation and plan fingerprints, checkpoint identity and shard coverage. Resume an interrupted extraction with the same arguments and inputs. The standalone `python -m decoupled_id cache --help` entry point uses the same feature code for a single pass.

The reference encoder used 224 × 224 letterboxed inputs, a 16 × 16 patch grid, and the final post-layer-norm visual features before projection. CUDA used BF16, with the pooled descriptors stored in float32. Expect **8,404 frames**, **41,834 masks**, **0 missing appearance** and **58 missing environment descriptors**. A GPU without BF16 support uses FP16. Different arithmetic, library versions or batch shapes can affect scores near a decision threshold.

For each group, the evaluator selects its recovery threshold and top-score margin on the calibration videos under a 10% empirical new-to-old claim cap. It then selects a new-ID threshold under a 10% old-to-new error cap. Note that greedy video selection for `min_cal_new=30` concentrates 34 of the 66 calibration new-candidate appearances in a single video (`video_id=273`, and 46/66 across two videos), so single-point calibrated thresholds should be interpreted alongside the published counts and intervals. The test replay uses these locked thresholds and 1,000 paired video bootstrap draws. See the measured settings for group thresholds and structural parameters. [Reference settings](../results/ovis/settings.json)

## 5. Check the outputs

| Check | Reference value |
| --- | --- |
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

## Regenerate the figures

With Matplotlib 3.7 or newer installed, render all three SVGs directly from the published table. The second command draws a separate set from a newly generated report.

```bash
python -m pip install "matplotlib>=3.7"
python tools/plot_results.py
python tools/plot_results.py --metrics runs/ovis/report/metrics.csv --out runs/ovis/figures
```

The figures report return-frame decisions under ground-truth identity histories and category-matched mask candidates. Raw frames, annotations, model weights and per-instance caches remain local inputs and outputs of the reproduction procedure.
