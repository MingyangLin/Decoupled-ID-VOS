# Decoupled-ID-VOS: SAM-MEM Pilot Experiments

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

After a gap in memory updates, can a tracker recover more IDs by combining appearance with geometry and local context? I split 133 OVIS training videos by video ID, reserving 3 for development, 30 for calibration and 100 for testing. The 1,224 test events include competition for existing IDs and appearances of new objects.

Each event covers one video and one ground-truth category. I built the history of that category from the first frame through $t_0$, then froze it for 1, 5 or 15 annotation steps. Objects could remain visible during the gap. At $t_q$, I hid the IDs of all visible masks in that category and shuffled the masks. All six methods compared the same candidates with the stored IDs of that category.

#### Memory construction

I computed shared feature maps $F_t$ for the five appearance-based methods using a frozen OpenAI ViT-L/14 encoder through OpenCLIP. For each ground-truth ID, I maintained an identity record containing the latest mask, the last two valid boxes, the latest valid context descriptor and a FIFO queue of the six latest valid appearance descriptors. Rejection by the [appearance prototype bank](decoupled_id/matching.py#L55) did not block any of these updates.

I initialized the bank $P$ with the first valid appearance descriptor. For each subsequent valid appearance descriptor $f_{\mathrm{id}}$, I used the highest cosine similarity to any prototype, rescaled to $r=(1+\max_{p\in P}\cos(f_{\mathrm{id}},p))/2$.

- $r \le 0.55$ — I left the bank unchanged.
- $0.55 < r \le 0.95$ — I added a prototype. If all six slots were full, I first merged the two most similar stored prototypes.
- $r > 0.95$ — I combined the closest prototype (80%) with the new descriptor (20%) and normalized the result.

#### Scoring candidate matches

Each method scored query mask $i$ against stored ID $j$ to obtain $S_{ij}$. I used cosine similarity rescaled to $[0,1]$ for appearance and context. The [geometry score](decoupled_id/matching.py#L115) decreases as a Gaussian function of the distance between predicted and observed boxes, with more weight on centre coordinates than on width and height.

| Method | How I computed the score |
| --- | --- |
| `iou` | Mask IoU with the last observed mask |
| `last` | Appearance similarity to the latest valid descriptor |
| `fifo` | Highest appearance similarity in the FIFO queue |
| `diversity` | Highest appearance similarity in the prototype bank |
| `fixed` | Weighted mean of the `diversity` score, geometry and context, with weights 1, 0.5 and 0.25, respectively |
| `decay` | Same cues as `fixed`, with the geometry and context weights decaying separately as their observations age |

#### Bidirectional matching and calibration

In each row, other IDs compete for the same mask. In each column, other masks compete for the same ID. I computed the [bidirectional margin](decoupled_id/matching.py#L185) by subtracting the strongest competing score in either direction from $S_{ij}$. A missing competitor imposes no constraint ($\max\varnothing=-\infty$).

$$
\Delta_{ij} = S_{ij} - \max\bigl(\max_{k\ne j} S_{ik}, \max_{\ell\ne i} S_{\ell j}\bigr).
$$

I restored ID $j$ only when the score reached $\tau_{\mathrm{rec}}$ and the lead in both directions reached $\delta>0$. This ensures one-to-one matches.

$$
\mathrm{Recover}(i,j) \iff S_{ij} \ge \tau_{\mathrm{rec}} \quad\land\quad \Delta_{ij} \ge \delta.
$$

I assigned a new ID to an [eligible mask](decoupled_id/matching.py#L175) when $\max_j S_{ij} < \tau_{\mathrm{new}}$, with $\tau_{\mathrm{new}} < \tau_{\mathrm{rec}}$. I deferred all other decisions.

I [calibrated each method](decoupled_id/evaluation.py#L95) in two steps. First, I chose $\tau_{\mathrm{rec}}$ and $\delta$ to maximize recoveries while allowing at most 10% of new objects to claim old IDs. Then I chose $\tau_{\mathrm{new}}$ to identify as many new objects as possible while assigning new IDs to at most 10% of returning objects. I froze the [thresholds](results/ovis/settings.json) before testing.

For data preparation, calibration details and commands, see the [reproduction guide](docs/reproduce.md).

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

### Experiment A · Category-guided ID recovery on OVIS

#### Evaluation metrics

I counted each query mask once per event for each method. An event can contain several masks, and the same object can appear in several events. For the primary analysis, I pooled the counts across all 1,224 test events before computing rates.

A **return** is a query mask whose true ID was already in the frozen history. I grouped the 3,940 returns by outcome. Each mask either recovered its original ID ($C$), received a different existing ID ($W$), received a new ID in error ($F$) or remained undecided ($U$). The total is $N=C+W+F+U$. Decision coverage counts every ID assignment, including incorrect ones.

A **new appearance** is a query mask whose true ID was absent from a nonempty history. Across 27 videos, I counted $M=62$ such appearances. Of these, $A$ received an existing ID in error.

| Metric | Calculation | Example for `fixed` |
| --- | --- | --- |
| Correct recovery | $C/N$ | 2,428 / 3,940 = 61.62% |
| Decision coverage | $(C+W+F)/N=1-U/N$ | (2,428 + 145 + 261) / 3,940 = 71.93% |
| Wrong existing ID | $W$ as a count, $W/N$ as a rate | 145 / 3,940 = 3.68% |
| New object assigned an existing ID | $A/M$ | 5 / 62 = 8.06% |

For [95% confidence intervals](results/ovis/metrics.csv), I resampled whole videos with replacement 1,000 times and took the 2.5th and 97.5th percentiles. For paired comparisons, I computed the difference between methods on the same resampled videos in each draw.

#### Results by method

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

#### Supplementary analysis A1 · Sensitivity to aggregation

Does the recovery ranking depend on how much weight each event receives? I designed both supplementary analyses after inspecting the pilot results and reused the original test decisions with their thresholds fixed.

**Candidate micro** pools all 3,940 returns. For **event macro**, I averaged the recovery rates of the 1,178 events with at least one return. For **video macro**, I pooled returns within each video and averaged the 100 video rates. I excluded units with a zero denominator for the metric in question. For example, new-object claims have 62 eligible appearances across 58 events and 27 videos.

| ID recovery | Candidate micro | Event macro | Video macro |
| --- | ---: | ---: | ---: |
| `iou` | 53.71% | 52.94% | 54.35% |
| `last` | 41.90% | 45.85% | 44.32% |
| `fifo` | 45.46% | 49.73% | 47.66% |
| `diversity` | 44.52% | 49.35% | 47.01% |
| `fixed` | 61.62% | 62.78% | 61.60% |
| `decay` | 48.65% | 50.03% | 49.11% |
| Fixed − diversity (pp, 95% CI) | +17.11 [14.21, 19.85] | +13.43 [10.12, 17.03] | +14.58 [11.09, 17.98] |

![Recovery under three weighting schemes and paired differences with 95% video-bootstrap intervals](results/ovis/figures/aggregation.svg)

The six methods kept the same recovery ranking. Fixed fusion led diversity memory under all three weightings, although the gap narrowed when each event counted equally. Compared with diversity memory, fixed fusion also increased the rate of assigning a different existing ID by 1.17, 1.59 and 1.06 percentage points in candidate, event and video order. Decayed fusion's smaller recovery advantage over diversity memory was sensitive to weighting. Its 95% interval excluded zero for candidate micro alone. [Rates and sample sizes](results/ovis/sensitivity.csv) · [Paired differences and 95% intervals](results/ovis/sensitivity_pairs.csv)

#### Supplementary analysis A2 · Returning objects per event

I grouped events by the number of query masks whose true IDs were already in the same-category history. I excluded new arrivals from this count. I pooled returns within each group and compared the two fusion methods with the same appearance bank. The highest group contained 6–13 returns in this test set.

| Returns per event | Events | Returns | Diversity | Fixed | Decay | Fixed − diversity (pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–2 | 537 | 904 | 55.75% | 62.61% | 49.89% | +6.86 [1.16, 12.92] |
| 3–5 | 467 | 1,775 | 43.27% | 61.07% | 49.52% | +17.80 [13.58, 21.98] |
| 6+ | 174 | 1,261 | 38.22% | 61.70% | 46.55% | +23.47 [19.37, 27.07] |

![Candidate-level recovery and paired differences from diversity memory by number of returning objects](results/ovis/figures/object_count.svg)

The 174 events with at least six returns account for 14.77% of eligible events and 32.01% of returns. They receive more weight under candidate micro. Fixed fusion recovered about 61–63% in each group, while diversity memory fell from 55.75% to 38.22%. The larger gap in the last group came mostly from lower appearance-only recovery. The groups also differ in video composition, so this comparison cannot isolate the effect of object count. [All six methods](results/ovis/sensitivity.csv) · [Analysis code](decoupled_id/A/sensitivity.py)

## Future work

In this pilot, fixed fusion of appearance, geometry and local context raised overall ID recovery from 44.52% to 61.62% compared with the same appearance bank alone. The overall ranking held when I weighted events or videos equally. Among the 372 returns with large displacements, fixed fusion restored fewer original IDs and made more wrong assignments than appearance alone.

I plan to build the full memory subsystem and integrate it with a promptable streaming video segmenter such as SAM 3. With the segmenter supplying the masks, I will measure how often a returning object recovers its original ID after a prompt change, how long recovery takes, and how much memory the tracker uses.

## Reproduce

For feature extraction, use Linux and an NVIDIA GPU with a driver compatible with the CUDA 12.8 builds of PyTorch and torchvision in [requirements.txt](requirements.txt). From the repository root, create the reference Python 3.12.3 environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

~~~bash
uv venv --python 3.12.3 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
~~~

For details, see the [reproduction guide](docs/reproduce.md).

## Code and data flow

| Stage | Implementation | Input and output |
| --- | --- | --- |
| Plan | [data.py](decoupled_id/data.py) | Reads OVIS annotations and locks video splits and query events in `events.json`. |
| Cache | [features.py](decoupled_id/features.py) and [data.py](decoupled_id/data.py) | Applies the same resize and padding to frames and masks. Pools foreground and ring patch features once per required frame and caches instance descriptors, masks and boxes. |
| History | [Experiment A](decoupled_id/A/history.py) | Groups events by video and category and admits only observations of that category through $t_0$. |
| Match | [matching.py](decoupled_id/matching.py#L82) | Builds each method's memory, scores candidate–ID pairs and enforces one-to-one assignment. |
| Evaluate | [evaluation.py](decoupled_id/evaluation.py) | Chooses thresholds on calibration videos, replays the six methods on test events and computes intervals by resampling whole videos. |

The [CLI](decoupled_id/cli.py) connects these stages.
