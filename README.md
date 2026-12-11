# Decoupled-ID-VOS

[简体中文](README.zh-CN.md) · [Reproduction guide](docs/reproduce.md) · [Results](results/ovis/metrics.csv)

## Introduction

Suppose a user asks a streaming video segmenter to track “cats.” It finds a black cat and a white cat and assigns each an ID. The user narrows the prompt to “black cats,” then switches back to “cats.” The white cat should recover its original ID, and a cat that entered the scene in the meantime should receive a new one. What should the tracker remember about the white cat while its mask is no longer being updated?

## Proposed framework

I propose keeping two kinds of memory. A pixel cache (L1) helps propagate a mask from one frame to the next. A separate object memory (L2) keeps the object's persistent ID and a history of trusted observations. When a prompt change drops the white cat from the active tracks, the tracker can release its pixel cache and keep its identity record.

![Proposed tracker with separate paths for mask propagation and detection, an identity matcher and two memory stores](docs/framework.svg)

*Proposed memory subsystem for promptable video tracking. The OVIS pilot below tests the state extraction and ID matching steps shown in the middle of the figure.*

For each observed mask, I represent the object by $s_t = (f_{\mathrm{id}}, c_{\mathrm{geo}}, c_{\mathrm{env}})$. I pool features inside the mask for foreground appearance, use its bounding-box centre and size for geometry, and pool features in a narrow ring outside the mask for local context. When a candidate mask appears, the matcher compares these cues with stored records. If one record scores high enough and has a clear lead over competing matches, the candidate recovers that ID. Low scores across all records can open a new ID. Ambiguous cases remain undecided.

## OVIS pilot design

To test whether these cues could recover an ID after a gap, I used OVIS instance masks and annotated track identities. Each event selects one video, one category and two annotated frames. I built the identity history up to the first frame, froze it for 1, 5 or 15 annotation steps, and presented all visible masks of the selected category at the return frame in shuffled order with their IDs hidden. Each method makes one decision per candidate. An object may remain visible during the simulated gap.

I drew 133 videos from the OVIS training split and assigned whole videos to development (3), calibration (30) and testing (100). Sampling retained same-category competition and newly appearing instances. The test set contains 1,224 events. For the five methods that use appearance, I used the same frozen OpenAI ViT-L/14 encoder through OpenCLIP. I pooled patch features over the mask interior for appearance and excluded visible masks of the same category from the surrounding ring. I calibrated each method separately, first limiting how often a new object could claim an old ID, then how often a returning object could receive a new ID. Each limit was 10% on the calibration set. [Run settings](results/ovis/settings.json) · [OVIS dataset](https://ovis-workshop.github.io/)

| Method | Information available at the return frame |
| --- | --- |
| `iou` | Overlap with the last observed mask in image coordinates |
| `last` | Appearance from the most recent valid observation |
| `fifo` | Best appearance match among the six most recent valid observations |
| `diversity` | Best appearance match in a six-slot bank that can reject, average or merge observations |
| `fixed` | The same diversity bank, predicted box geometry and the most recent valid background ring, combined with fixed weights |
| `decay` | The same three cues, with geometry and ring weights decreasing with the age of each observation |

## Results

Recovery counts a returning object only if it receives its original ID. Decision coverage counts any binding decision, including assignment to a different existing ID or creation of a new ID. Both percentages use all 3,940 returns. New-object claims have a separate denominator of 62 appearances from 27 videos. [Outcome counts and 95% intervals](results/ovis/metrics.csv)

| Method | Correct recovery | Decision coverage | Wrong existing ID | New object claims an existing ID |
| --- | ---: | ---: | ---: | ---: |
| `iou` | 53.71% | 64.64% | 106 | 2/62 |
| `last` | 41.90% | 47.64% | 55 | 2/62 |
| `fifo` | 45.46% | 49.64% | 84 | 3/62 |
| `diversity` | 44.52% | 56.45% | 99 | 3/62 |
| `fixed` | **61.62%** | **71.93%** | 145 | 5/62 |
| `decay` | 48.65% | 53.86% | 58 | 2/62 |

![Identity decisions at the return frame](results/ovis/figures/outcomes.svg)

**How long does the last mask remain useful?** Matching by mask overlap recovered 85.03% of returning IDs after one step, 49.73% after five and 25.54% after fifteen. The gap runs from the end of the shared history to the query frame. An individual object may have been last observed earlier. Only five history prefixes were sampled at all three gaps, so the curve also reflects differences between sampled events. [Results by gap](results/ovis/metrics.csv)

![Correct ID recovery for all six methods after 1, 5 and 15 annotation steps](results/ovis/figures/recovery_by_gap.svg)

**What did the additional cues buy?** Relative to the same appearance bank, fixed fusion correctly recovered 674 more returns and made 610 more binding decisions. Wrong existing-ID assignments rose from 99 to 145. In a supplementary paired comparison, the changes in recovery, coverage and wrong existing-ID rate were +17.11, +15.48 and +1.17 percentage points. The respective 95% video-bootstrap intervals were [14.21, 19.85], [12.74, 18.05] and [0.20, 2.20] (1,000 resamples). Geometry and the ring enter together, and the methods calibrate separately. The contrast measures their combined configuration. [Supplementary comparisons](results/ovis/supplementary_pairs.csv)

**How does displacement affect matching?** Here *d* is the distance between the centres of the old and returning masks’ bounding boxes, divided by the diagonal of the old box. The two groups contain 3,568 returns with *d* < 1 and 372 with *d* ≥ 1.

| Method | Recovery, *d* < 1 | Recovery, *d* ≥ 1 | Wrong old ID, *d* < 1 | Wrong old ID, *d* ≥ 1 |
| --- | ---: | ---: | ---: | ---: |
| `iou` | 59.30% | 0.00% | 2.66% | 2.96% |
| `last` | 45.91% | 3.49% | 1.35% | 1.88% |
| `fifo` | 49.52% | 6.45% | 1.99% | 3.49% |
| `diversity` | 48.21% | 9.14% | 2.38% | 3.76% |
| `fixed` | 67.29% | 7.26% | 2.61% | 13.98% |
| `decay` | 53.25% | 4.57% | 1.21% | 4.03% |

![Recovery and wrong bindings under displacement](results/ovis/figures/displacement.svg)

Fixed fusion improved recovery over the appearance bank below one diagonal. At one diagonal or more (68 videos), last-mask IoU recovered 0/372. Fixed fusion recovered 27 objects versus 34 for the appearance bank and assigned 52 to the wrong old ID versus 14. This group accounts for 38 of the 46 additional wrong bindings across all returns. Each error is counted at the return frame. [Counts and 95% intervals](results/ovis/metrics.csv) · [Geometry score quantiles](results/ovis/geometry.csv)

**Does ageing the cues help?** Compared with fixed fusion, age decay reduced wrong existing-ID assignments from 145 to 58 and increased deferred returns from 1,106 to 1,818. Overall recovery fell from 61.62% to 48.65% at the calibrated thresholds. [Prespecified paired comparisons](results/ovis/paired.csv)

**Which appearance history helps?** Overall recovery was 41.90% with the most recent appearance alone, 45.46% with the six most recent views (FIFO) and 44.52% with the six-slot diversity bank. Both banks improved on the single observation in this sample. The paired difference between diversity and FIFO was −0.94 percentage points (95% interval [−2.31, +0.31]), leaving the choice of retention rule open. [Outcome counts](results/ovis/metrics.csv) · [Paired comparison](results/ovis/paired.csv)

## Future work

In this pilot, fixed fusion of appearance, geometry and local context raised overall ID recovery from 44.52% to 61.62% compared with the same appearance bank alone. After large movements, fixed fusion recovered fewer IDs and made more wrong assignments than appearance alone.

I plan to build the full memory subsystem and integrate it with a promptable streaming video segmenter such as SAM 3. With the segmenter supplying the masks, I will measure how often a returning object recovers its original ID after a prompt change, how long recovery takes, and how much memory the tracker uses.

## Reproduce

From the repository root on a Linux machine with an NVIDIA GPU, install the project and its experiment and plotting dependencies from one file. It selects the CUDA 12.8 builds of PyTorch and torchvision used in the OVIS run. If your Python 3.12.3 environment is already active, run only the last command. [Requirements](requirements.txt) · [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

~~~bash
uv venv --python 3.12.3 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
~~~

Check that PyTorch can compute on your GPU, then prepare the annotated OVIS training frames and the OpenAI ViT-L/14 checkpoint. The guide gives the expected input layout, checkpoint identity and commands for `plan`, `cache` and `evaluate`. [GPU check](docs/reproduce.md#check-the-gpu) · [OVIS inputs and commands](docs/reproduce.md#2-prepare-the-inputs) · [OpenAI checkpoints](https://github.com/openai/CLIP/blob/main/clip/clip.py) · [OpenCLIP](https://github.com/mlfoundations/open_clip)

To rebuild the three figures from the published tables, run the plotting script. [Recovery by gap length](results/ovis/figures/recovery_by_gap.svg) · [Plotting code](tools/plot_results.py)

~~~bash
python tools/plot_results.py
~~~

## Code and data flow

| Stage | Implementation | Input and output |
| --- | --- | --- |
| Plan | [data.py](decoupled_id/data.py) | Reads OVIS annotations and locks video splits and query events in `events.json`. |
| Cache | [features.py](decoupled_id/features.py) and [data.py](decoupled_id/data.py) | Applies the same resize and padding to frames and masks. Pools foreground and ring patch features once per required frame and caches instance descriptors, masks and boxes. |
| Match | [matching.py](decoupled_id/matching.py) | Builds each method's memory from the shared history, scores candidate–ID pairs and enforces one-to-one assignment. |
| Evaluate | [evaluation.py](decoupled_id/evaluation.py) | Chooses thresholds on calibration videos, replays the six methods on test events and computes intervals by resampling whole videos. |

The [CLI](decoupled_id/cli.py) connects these stages.
