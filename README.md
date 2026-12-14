# Decoupled-ID-VOS: SAM-MEM Pilot Experiments

[简体中文](README.zh-CN.md) · [Reproduction guide](docs/reproduce.md) · [Results](#results) · [A metrics](results/ovis/A/metrics.csv) · [B metrics](results/ovis/B/metrics.csv)

![OVIS elephant herd with known IDs through frame 9 and predicted IDs at frame 24 after 15 frames of frozen memory](docs/demo.png)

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

I [calibrated each method](decoupled_id/evaluation.py#L96) in two steps. First, I chose $\tau_{\mathrm{rec}}$ and $\delta$ to maximize recoveries while allowing at most 10% of new objects to claim old IDs. Then I chose $\tau_{\mathrm{new}}$ to identify as many new objects as possible while assigning new IDs to at most 10% of returning objects. I froze the [thresholds](results/ovis/A/settings.json) before testing.

For data preparation, calibration details and commands, see the [reproduction guide](docs/reproduce.md).

### Experiment B · Whole-frame ID recovery without category labels

Can an object recover its ID when every visible mask competes for every stored ID in the video? I kept [A's video split](configs/ovis_splits.json) of 3 development, 30 calibration and 100 test videos. I sampled up to three windows per video at each gap of 1, 5 and 15 annotation steps. This gave me 27 development, 270 calibration and 900 test events. In 896 test events, at least two masks competed for matches.

Each event is a single video and a pair of frames $(t_0,t_q)$. I updated every observed ID from the start of the video through $t_0$, froze the records and shuffled all visible masks at $t_q$ after hiding their IDs. A target could remain visible throughout the gap or be absent at $t_0$. Ground-truth masks and historical IDs supplied the observations. The sampler, feature extractor and matcher used no category labels.

#### Memory construction

I extracted a separate set of feature maps $F_t$ with the frozen OpenAI ViT-L/14 encoder. For each mask, I pooled appearance inside the foreground. I excluded the union of all visible masks and the padded image area from the context ring. This keeps a neighbouring instance out of the context descriptor even when it belongs to another category.

Each ID retained its latest mask, two most recent valid boxes, latest valid context, six most recent appearances and a six-slot prototype bank. I used the same [prototype update rule](decoupled_id/matching.py#L55) as in A. All 40,608 masks had valid appearance features. When one of the 222 unavailable context observations occurred, I kept the last valid context in the history. I normalized each fused score over its available cues.

#### Scoring candidate matches

For each method I formed one matrix $S$ with a row for every query mask and a column for every ID observed through $t_0$. I kept the six scoring rules from A and selected the [thresholds below](results/ovis/B/settings.json) on B's own calibration events.

| Method | Evidence for a query–ID pair | $\tau_{\mathrm{rec}}$ | $\delta$ | $\tau_{\mathrm{new}}$ |
| --- | --- | ---: | ---: | ---: |
| `iou` | Mask IoU with the last visible mask of that ID | 0.05 | 0.1 | 0 |
| `last` | Similarity to the latest valid appearance | 0.92 | 0.005 | 0.82 |
| `fifo` | Highest similarity among the six most recent valid appearances | 0.82 | 0.005 | 0 |
| `diversity` | Highest similarity in the six-slot prototype bank | 0.92 | 0.005 | 0.88 |
| `fixed` | Weighted mean of prototype, geometry and context scores with weights 1, 0.5 and 0.25 | 0.88 | 0.005 | 0.75 |
| `decay` | Same inputs as fixed fusion, with separate age decay for geometry and context | 0.65 | 0.02 | 0 |

#### Bidirectional matching and calibration

For a mask $i$ and an ID $j$, I compared their score with the best alternative in the same row and the best alternative in the same column. I restored the ID only if $S_{ij}\ge\tau_{\mathrm{rec}}$ and the [bidirectional margin](decoupled_id/matching.py#L185) reached $\delta$. All masks competed in the same assignment, so an old ID could be used at most once per event.

I calibrated each method on 1,360 returns and 70 new appearances. I first maximized correct recoveries under a 10% cap on new objects assigned an old ID. I then maximized correct new registrations under a 10% cap on returns assigned a new ID. I froze both thresholds and the margin before testing. An eligible unmatched mask received a new ID only if its best score was strictly below $\tau_{\mathrm{new}}$. All other masks remained undecided.

[Reproduce Experiment B](docs/reproduce.md#experiment-b) · [Whole-frame sampling](decoupled_id/B/sampling.py)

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

For [95% confidence intervals](results/ovis/A/metrics.csv), I resampled whole videos with replacement 1,000 times and took the 2.5th and 97.5th percentiles. For paired comparisons, I computed the difference between methods on the same resampled videos in each draw.

#### Results by method

| Method | Correct recovery | Decision coverage | Wrong existing ID | New object claims an existing ID |
| --- | ---: | ---: | ---: | ---: |
| `iou` | 53.71% | 64.64% | 106 | 2/62 |
| `last` | 41.90% | 47.64% | 55 | 2/62 |
| `fifo` | 45.46% | 49.64% | 84 | 3/62 |
| `diversity` | 44.52% | 56.45% | 99 | 3/62 |
| `fixed` | **61.62%** | **71.93%** | 145 | 5/62 |
| `decay` | 48.65% | 53.86% | 58 | 2/62 |

<details>
<summary>View Experiment A tables for decisions, gaps and displacement</summary>

![Experiment A results for all six methods](results/ovis/A/figures/tables.svg)

</details>

![Identity decisions at the return frame](results/ovis/A/figures/outcomes.svg)

**How long does the last mask remain useful?** Matching by mask overlap recovered 85.03% of returning IDs after one step, 49.73% after five and 25.54% after fifteen. The gap runs from the end of the shared history to the query frame. An individual object may have been last observed earlier. Only five history prefixes were sampled at all three gaps, so the curve also reflects differences between sampled events. [Results by gap](results/ovis/A/metrics.csv)

![Correct ID recovery for all six methods after 1, 5 and 15 annotation steps](results/ovis/A/figures/recovery_by_gap.svg)

**What did the additional cues buy?** Relative to the same appearance bank, fixed fusion correctly recovered 674 more returns and made 610 more binding decisions. Wrong existing-ID assignments rose from 99 to 145. In a supplementary paired comparison, the changes in recovery, coverage and wrong existing-ID rate were +17.11, +15.48 and +1.17 percentage points. The respective 95% video-bootstrap intervals were [14.21, 19.85], [12.74, 18.05] and [0.20, 2.20] (1,000 resamples). Geometry and the ring enter together, and the methods calibrate separately. The contrast measures their combined configuration. [Supplementary comparisons](results/ovis/A/supplementary_pairs.csv)

**How does displacement affect matching?** Here *d* is the distance between the centres of the old and returning masks’ bounding boxes, divided by the diagonal of the old box. The two groups contain 3,568 returns with *d* < 1 and 372 with *d* ≥ 1.

| Method | Recovery, *d* < 1 | Recovery, *d* ≥ 1 | Wrong old ID, *d* < 1 | Wrong old ID, *d* ≥ 1 |
| --- | ---: | ---: | ---: | ---: |
| `iou` | 59.30% | 0.00% | 2.66% | 2.96% |
| `last` | 45.91% | 3.49% | 1.35% | 1.88% |
| `fifo` | 49.52% | 6.45% | 1.99% | 3.49% |
| `diversity` | 48.21% | 9.14% | 2.38% | 3.76% |
| `fixed` | 67.29% | 7.26% | 2.61% | 13.98% |
| `decay` | 53.25% | 4.57% | 1.21% | 4.03% |

![Recovery and wrong bindings under displacement](results/ovis/A/figures/displacement.svg)

Fixed fusion improved recovery over the appearance bank below one diagonal. At one diagonal or more (68 videos), last-mask IoU recovered 0/372. Fixed fusion recovered 27 objects versus 34 for the appearance bank and assigned 52 to the wrong old ID versus 14. This group accounts for 38 of the 46 additional wrong bindings across all returns. Each error is counted at the return frame. [Counts and 95% intervals](results/ovis/A/metrics.csv) · [Geometry score quantiles](results/ovis/A/geometry.csv)

**Does ageing the cues help?** At the separately calibrated thresholds, decayed fusion had a significantly lower rate of assigning returning objects to the wrong existing ID than fixed fusion (1.47% vs. 3.68%, 58 vs. 145 errors). The paired difference was −2.21 percentage points (95% video-bootstrap CI [−3.17, −1.31]). Deferrals increased from 1,106 to 1,818, and recovery fell from 61.62% to 48.65%. [Prespecified paired comparisons](results/ovis/A/paired.csv)

**Which appearance history helps?** Overall recovery was 41.90% with the most recent appearance alone, 45.46% with the six most recent views (FIFO) and 44.52% with the six-slot diversity bank. Both banks improved on the single observation in this sample. The paired difference between diversity and FIFO was −0.94 percentage points (95% interval [−2.31, +0.31]), leaving the choice of retention rule open. [Outcome counts](results/ovis/A/metrics.csv) · [Paired comparison](results/ovis/A/paired.csv)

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

![Recovery under three weighting schemes and paired differences with 95% video-bootstrap intervals](results/ovis/A/figures/aggregation.svg)

The six methods kept the same recovery ranking. Fixed fusion led diversity memory under all three weightings, although the gap narrowed when each event counted equally. Compared with diversity memory, fixed fusion also increased the rate of assigning a different existing ID by 1.17, 1.59 and 1.06 percentage points in candidate, event and video order. Decayed fusion's smaller recovery advantage over diversity memory was sensitive to weighting. Its 95% interval excluded zero for candidate micro alone. [Rates and sample sizes](results/ovis/A/sensitivity.csv) · [Paired differences and 95% intervals](results/ovis/A/sensitivity_pairs.csv)

#### Supplementary analysis A2 · Returning objects per event

I grouped events by the number of query masks whose true IDs were already in the same-category history. I excluded new arrivals from this count. I pooled returns within each group and compared the two fusion methods with the same appearance bank. The highest group contained 6–13 returns in this test set.

| Returns per event | Events | Returns | Diversity | Fixed | Decay | Fixed − diversity (pp, 95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–2 | 537 | 904 | 55.75% | 62.61% | 49.89% | +6.86 [1.16, 12.92] |
| 3–5 | 467 | 1,775 | 43.27% | 61.07% | 49.52% | +17.80 [13.58, 21.98] |
| 6+ | 174 | 1,261 | 38.22% | 61.70% | 46.55% | +23.47 [19.37, 27.07] |

![Candidate-level recovery and paired differences from diversity memory by number of returning objects](results/ovis/A/figures/object_count.svg)

The 174 events with at least six returns account for 14.77% of eligible events and 32.01% of returns. They receive more weight under candidate micro. Fixed fusion recovered about 61–63% in each group, while diversity memory fell from 55.75% to 38.22%. The larger gap in the last group came mostly from lower appearance-only recovery. The groups also differ in video composition, so this comparison cannot isolate the effect of object count. [All six methods](results/ovis/A/sensitivity.csv) · [Analysis code](decoupled_id/sensitivity.py)

### Experiment B · Whole-frame ID recovery on OVIS

#### Evaluation metrics

I used the same [evaluation metrics](#evaluation-metrics) and paired video bootstrap as in Experiment A. Across 900 test events in 100 videos, I counted 3,915 returns and 73 new appearances. I compared methods within B because the two experiments differ in sampled windows, candidate sets and context features.

#### Results by method

| Method | Correct recovery | Decision coverage | Wrong existing ID | New object claims an existing ID |
| --- | ---: | ---: | ---: | ---: |
| `iou` | **62.09%** | 66.08% | 156 | 2/73 |
| `last` | 42.68% | 48.12% | 52 | 3/73 |
| `fifo` | 54.48% | 58.16% | 144 | 5/73 |
| `diversity` | 45.90% | 57.39% | 83 | 4/73 |
| `fixed` | 60.61% | **71.37%** | 167 | 2/73 |
| `decay` | 56.81% | 57.50% | 27 | 1/73 |

<details>
<summary>View Experiment B tables for decisions, gaps and displacement</summary>

![Experiment B results for all six methods](results/ovis/B/figures/tables.svg)

</details>

![Whole-frame decisions for returning and new objects](results/ovis/B/figures/outcomes.svg)

**Which method recovered the most IDs?** Last-mask IoU recovered 2,431 IDs (62.09%), 58 more than fixed fusion (60.61%). The paired difference for fixed fusion minus IoU was −1.48 percentage points (exploratory 95% interval [−3.69, +0.57]). The interval includes zero. Fixed fusion made the most decisions, including 254 returns assigned a new ID in error. [Counts and intervals](results/ovis/B/metrics.csv) · [Paired estimates](results/ovis/B/sensitivity_pairs.csv)

**How long does the last mask remain useful?** IoU recovered 91.08%, 61.67% and 32.50% of returns after 1, 5 and 15 steps. Fixed fusion recovered 81.25%, 59.16% and 40.72%. At 15 steps, fixed fusion led all six methods. Each gap starts at the shared cutoff $t_0$. Only five video–cutoff pairs appear at all three gaps, so the samples also differ in composition.

![Recovery by gap for all six methods](results/ovis/B/figures/recovery_by_gap.svg)

**What did the additional cues buy?** Compared with the diversity bank, fixed fusion recovered 576 more IDs and made 84 more wrong old-ID assignments. Recovery increased by 14.71 percentage points (95% interval [11.10, 17.97]), coverage by 13.97 [10.67, 17.19] and the wrong old-ID rate by 2.15 [1.10, 3.20]. I added geometry and context together and calibrated the methods separately. These differences describe the combined configuration. [Supplementary comparisons](results/ovis/B/supplementary_pairs.csv)

**How does displacement affect matching?** I divided the distance between the last observed and returning box centres by the diagonal of the last observed box. This relative displacement *d* was below one for 3,544 returns and at least one for 371 returns.

| Method | Recovery, *d* < 1 | Recovery, *d* ≥ 1 | Wrong old ID, *d* < 1 | Wrong old ID, *d* ≥ 1 |
| --- | ---: | ---: | ---: | ---: |
| `iou` | 68.59% | 0.00% | 3.47% | 8.89% |
| `last` | 46.67% | 4.58% | 1.21% | 2.43% |
| `fifo` | 58.04% | 20.49% | 2.88% | 11.32% |
| `diversity` | 49.66% | 9.97% | 2.03% | 2.96% |
| `fixed` | 66.51% | 4.31% | 3.50% | 11.59% |
| `decay` | 61.60% | 11.05% | 0.54% | 2.16% |

![Recovery and wrong existing IDs by relative displacement](results/ovis/B/figures/displacement.svg)

Among the 371 large displacements, FIFO recovered 76 IDs and fixed fusion recovered 16. They assigned 42 and 43 wrong existing IDs, respectively. IoU recovered none. At 15 steps, fixed fusion recovered 520 IDs versus 415 for IoU. Of that net gain of 105, **92 came from returns with *d* < 1** (507 versus 415). Only 13 came from the 257 returns with *d* ≥ 1. The advantage at a long gap came mainly from objects that stayed relatively close to their previous position. [Displacement counts](results/ovis/B/metrics.csv) · [Reconstruct the 15-step counts](docs/reproduce.md#check-the-15-step-counts)

**Does ageing the cues help?** At the separately calibrated thresholds, decayed fusion had a significantly lower rate of assigning returning objects to the wrong existing ID than fixed fusion (0.69% vs. 4.27%, 27 vs. 167 errors). The paired difference was −3.58 percentage points (95% video-bootstrap CI [−4.52, −2.65]). Deferrals increased from 1,121 to 1,664, and recovery fell by 3.81 percentage points (95% CI for the difference [−7.32, −0.26]). [Paired comparisons](results/ovis/B/paired.csv)

With a [new-ID threshold](results/ovis/B/settings.json) of zero, decayed fusion registered none of the 73 new appearances. It deferred 72 and assigned one an existing ID. Fixed fusion correctly registered 43, deferred 28 and assigned two an existing ID.

**Which appearance history helps?** Recovery rose from 42.68% for the latest appearance to 54.48% for FIFO and 45.90% for the diversity bank. FIFO recovered 336 more IDs than the diversity bank, with 61 additional wrong existing-ID assignments. The paired recovery difference for diversity minus FIFO was −8.58 percentage points (95% interval [−10.00, −7.22]). [Outcome counts](results/ovis/B/metrics.csv) · [Paired comparison](results/ovis/B/paired.csv)

## Future work

Fixed fusion improved recovery over the same appearance bank in both experiments. It also increased wrong bindings. For displacements of at least one box diagonal, fixed fusion recovered fewer IDs than the appearance bank in both experiments. Its 15-step lead in B came mostly from smaller displacements. I plan to study how observation age and the reliability of the position estimate should each affect the weights on geometry and context.

I plan to build the full memory subsystem and integrate it with a promptable streaming video segmenter such as SAM 3. With the segmenter supplying the masks, I will measure how often a returning object recovers its original ID after a prompt change, how long recovery takes, and how much memory the tracker uses.

## Reproduce

For feature extraction, use Linux and an NVIDIA GPU with a driver compatible with the CUDA 12.8 builds of PyTorch and torchvision in [requirements.txt](requirements.txt). From the repository root, create the reference Python 3.12.3 environment with [uv](https://docs.astral.sh/uv/getting-started/installation/).

~~~bash
uv venv --python 3.12.3 --seed .venv
source .venv/bin/activate
uv pip install -r requirements.txt
~~~

After [preparing the inputs](docs/reproduce.md#2-prepare-the-inputs), follow [Experiment A](docs/reproduce.md#3-lock-the-event-manifest) or [Experiment B](docs/reproduce.md#experiment-b). Each experiment has its own event manifest, descriptor cache and report. The video split is shared.

## Code and data flow

| Stage | Implementation | Input and output |
| --- | --- | --- |
| Plan | [A](decoupled_id/A/sampling.py) and [B](decoupled_id/B/sampling.py) | A samples within categories. B reuses the video split and samples whole-frame events. |
| Cache | [features.py](decoupled_id/features.py) and [data.py](decoupled_id/data.py) | Applies the same resize and padding to frames and masks. Pools foreground and ring patch features once per required frame and caches instance descriptors, masks and boxes. |
| History and queries | [A](decoupled_id/A/history.py) and [B](decoupled_id/B/history.py) | A selects the requested category. B admits every visible instance in each frame. |
| Match | [matching.py](decoupled_id/matching.py#L82) | Builds each method's memory, scores candidate–ID pairs and enforces one-to-one assignment. |
| Evaluate | [evaluation.py](decoupled_id/evaluation.py) | Chooses thresholds on calibration videos, replays the six methods on test events and computes intervals by resampling whole videos. |

Reference results live in separate [A](results/ovis/A/) and [B](results/ovis/B/) directories. Each protocol owns its sampler and history selection. Both use the same [statistical routines](decoupled_id/sensitivity.py). The [CLI](decoupled_id/cli.py) connects these stages. The [resumable extractor](tools/cache_as_ready.py) uses the same frame selection, cache writer and compatibility checks as single-pass extraction.
