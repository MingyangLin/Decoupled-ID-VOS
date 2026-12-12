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

### Experiment A · Category-guided ID recovery

I used OVIS instance masks and track IDs to test whether a tracker could recover an object's ID after a gap. Each event covers one video and one category. I used the ground-truth category to restrict the search to IDs of that category. I built their history from the start of the video through $t_0$ and froze it until the query frame $t_q$, 1, 5 or 15 annotation steps later. Objects could remain visible during the gap. At $t_q$, I shuffled the visible masks of that category and hid their IDs. All six methods saw the same candidates and made one decision per mask.

I split 133 OVIS training videos into three disjoint sets. I reserved 3 for development, used 30 to calibrate each method's decision thresholds and held out 100 for testing. The 1,224 test events included cases where several objects of the same category competed for IDs or a new object appeared. For the five methods that use appearance, I used a frozen OpenAI ViT-L/14 encoder through OpenCLIP to compute the shared feature maps $F_t$.

To compare all six methods on the same observations, I updated one [`_Track`](decoupled_id/matching.py#L82) per ground-truth ID through $t_0$. Each method scored matches using only the information listed below. Each record kept the latest mask, the two most recent valid boxes and the latest valid context descriptor. I maintained two appearance histories in parallel. A FIFO queue kept the six most recent valid descriptors, dropping the oldest when full. A [six-slot prototype bank](decoupled_id/matching.py#L55) rejected weak matches and blended near-duplicates into the closest prototype. If a new view needed its own slot in a full bank, I merged the two most similar existing prototypes before adding it.

I initialized each bank with the first valid appearance descriptor. For later observations, I used the closest prototype's similarity $r=(1+\max_p\cos(f_{\mathrm{id}},p))/2$. I skipped the update when $r\le 0.55$, added a prototype when $0.55<r\le 0.95$, and otherwise averaged the closest prototype (80%) with the observation (20%) and renormalized the result. At $t_q$, I used [thresholds calibrated separately for each method](results/ovis/settings.json). For query mask $i$ to recover stored ID $j$, its score $S_{ij}$ had to reach $\tau_{\mathrm{rec}}$ and beat both the best competing ID for that mask and the best competing mask for that ID by at least $\delta>0$. This bidirectional check ensures one-to-one matches. A missing competitor imposes no constraint ($\max\varnothing=-\infty$). I assigned a new ID to an [eligible mask](decoupled_id/matching.py#L175) if $\max_j S_{ij}<\tau_{\mathrm{new}}$, where $\tau_{\mathrm{new}}<\tau_{\mathrm{rec}}$. I deferred all remaining decisions.

$$
\begin{aligned}
\Delta_{ij} &= S_{ij} - \max\!\left\{\max_{k\ne j} S_{ik},\ \max_{\ell\ne i} S_{\ell j}\right\},\\
\mathrm{Recover}(i,j) &\iff S_{ij}\ge \tau_{\mathrm{rec}} \ \land\ \Delta_{ij}\ge\delta .
\end{aligned}
$$

For the data, calibration procedure and commands, see the [reproduction guide](docs/reproduce.md).

| Method | Information available at the return frame |
| --- | --- |
| `iou` | Overlap with the last observed mask in image coordinates |
| `last` | Appearance from the most recent valid observation |
| `fifo` | Best appearance match among the six most recent valid observations |
| `diversity` | Best appearance match in a six-slot bank that can reject, average or merge observations |
| `fixed` | The same diversity bank, predicted box geometry and the most recent valid background ring, combined with fixed weights |
| `decay` | The same three cues, with geometry and ring weights decreasing with the age of each observation |

<!--
### Experiment B · Category-agnostic ID recovery (planned)

How much does recovery depend on knowing the category of a returning object?
I will keep A's video splits, event windows, shuffled query masks, cached descriptors and six methods.
At each query I will search all IDs observed in the same video through $t_0$, with a separate
memory for each ID. Only the history filter changes. The query set and the cached context
features still use the original category annotations.

I will apply the same calibration procedure to each experiment and compare decisions on
matched queries. I will report recovery and new-object claims, separate wrong IDs within and
across categories, and resample whole videos for paired intervals.

The locked test split contains 34 videos with multiple categories. The search expands in
599 of 1,224 events. Of these, 555 have at least one query mask (1,459 returns and 35 new
appearances). I will report the full set and this subset separately. These are annotation
counts only. Joint matching of all masks in a frame would change the queries as well and
requires a separate experiment.
-->

<!--
### Experiment C · ID recovery across prompt changes with SAM 3 (planned)

When the prompt changes from “cats” to “black cats” and back, can the tracker restore
the white cat's original ID while giving a new cat its own ID?

I will run frozen SAM 3 on the same videos and prompt schedule with its native tracker
and with the proposed memory subsystem. In the second run, I will release the white cat's
L1 pixel cache when it leaves the prompt scope and retain its ID and trusted states in L2.
When the prompt broadens again, I will extract $s_t$ from each predicted mask and the
shared SAM 3 feature map. A confident match to a dormant record restores the ID and
rebuilds L1. I will use ground-truth masks and IDs only for evaluation.

I will report how often visible returning objects recover their original IDs and how often
new objects receive an old ID. I will separate missed detections from incorrect ID assignments,
measure the delay from prompt restoration to correct recovery, and compare peak GPU memory use.
-->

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

Check that PyTorch can compute on your GPU, then prepare the annotated OVIS training frames and the OpenAI ViT-L/14 checkpoint. The guide covers the input layout, checkpoint verification and the `plan` and `cache` steps. To reproduce the published results, [run Experiment A](docs/reproduce.md#run-experiment-a) with `evaluate --experiment A`. [GPU check](docs/reproduce.md#check-the-gpu) · [OVIS inputs and commands](docs/reproduce.md#2-prepare-the-inputs) · [Download ViT-L-14.pt](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) · [OpenCLIP](https://github.com/mlfoundations/open_clip)

To rebuild the three figures from the published tables, run the plotting script. [Recovery by gap length](results/ovis/figures/recovery_by_gap.svg) · [Plotting code](tools/plot_results.py)

~~~bash
python tools/plot_results.py
~~~

## Code and data flow

| Stage | Implementation | Input and output |
| --- | --- | --- |
| Plan | [data.py](decoupled_id/data.py) | Reads OVIS annotations and locks video splits and query events in `events.json`. |
| Cache | [features.py](decoupled_id/features.py) and [data.py](decoupled_id/data.py) | Applies the same resize and padding to frames and masks. Pools foreground and ring patch features once per required frame and caches instance descriptors, masks and boxes. |
| History | [Experiment A](decoupled_id/A/history.py) | Groups events by video and category and admits only observations of that category through $t_0$. |
| Match | [matching.py](decoupled_id/matching.py) | Builds each method's memory, scores candidate–ID pairs and enforces one-to-one assignment. |
| Evaluate | [evaluation.py](decoupled_id/evaluation.py) | Chooses thresholds on calibration videos, replays the six methods on test events and computes intervals by resampling whole videos. |

The [CLI](decoupled_id/cli.py) connects these stages.
