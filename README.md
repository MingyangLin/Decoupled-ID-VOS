# Decoupled-ID-VOS

[简体中文](README.zh-CN.md) · [Reproduction guide](docs/reproduce.md) · [Results](results/ovis/metrics.csv)

When a video tracker stops updating an object's identity, which cues help recover it at the next observation? This offline experiment compares the last known mask, foreground appearance, predicted box geometry and appearance in a ring around the object. Across 3,940 returning-object observations, fixed three-cue fusion recovered 61.62% of identities, compared with 44.52% for the same appearance bank alone. It also assigned more objects to the wrong existing ID. Large movements expose where this tradeoff is most acute.

## Experimental design

Each event selects one video, one category and two annotated frames. Ground-truth tracks establish the identity history up to the first frame. The experiment freezes that history, skips ahead by 1, 5 or 15 annotation steps, then presents all visible masks of the selected category in shuffled order, with their identities hidden. The matcher may restore an existing ID, create a new ID or defer. It makes one decision per candidate at the return frame. This protocol isolates association under ideal masks and history. The object may remain visible during the simulated gap.

The experiment draws 133 videos from the OVIS training split and assigns whole videos to development (3), calibration (30) and evaluation (100). Sampling retains same-category competition and newly appearing instances. The test set has 1,224 events. Five methods reuse features from a frozen OpenAI ViT-L/14 encoder run with OpenCLIP. Each method selects its own thresholds on the calibration videos, first under a 10% limit on new objects claiming an existing ID and then under a 10% limit on returning objects being assigned new IDs. These are empirical calibration limits. [Run settings](results/ovis/settings.json) · [OVIS dataset](https://ovis-workshop.github.io/)

| Method | Information available at the return frame |
| --- | --- |
| `iou` | Overlap with the last observed mask in image coordinates |
| `last` | Appearance from the most recent valid observation |
| `fifo` | Best appearance match among the six most recent valid observations |
| `diversity` | Best appearance match in a six-slot bank that can reject, average or merge observations |
| `fixed` | The same diversity bank, predicted box geometry and the most recent valid background ring, combined with fixed weights |
| `decay` | The same three cues, with geometry and ring weights decreasing with the age of each observation |

## Code and data flow

| Stage | Implementation | Input and output |
| --- | --- | --- |
| Plan | [data.py](decoupled_id/data.py) | Reads OVIS annotations and locks video splits and query events in `events.json`. |
| Cache | [features.py](decoupled_id/features.py) and [data.py](decoupled_id/data.py) | Applies the same resize and padding to frames and masks. Pools foreground and ring patch features once per required frame and caches instance descriptors, masks and boxes. |
| Match | [matching.py](decoupled_id/matching.py) | Builds each method's memory from the shared history, scores candidate–ID pairs and enforces one-to-one assignment. |
| Evaluate | [evaluation.py](decoupled_id/evaluation.py) | Chooses thresholds on calibration videos, replays the six methods on test events and computes intervals by resampling whole videos. |

The [CLI](decoupled_id/cli.py) connects these stages. The [tests](tests/) cover event planning, cache handling, matching edge cases and metrics.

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

**What did the additional cues buy?** Relative to the same appearance bank, fixed fusion correctly recovered 674 more returns and made 610 more binding decisions. Wrong existing-ID assignments rose from 99 to 145. In a supplementary paired comparison, the changes in recovery, coverage and wrong existing-ID rate were +17.11, +15.48 and +1.17 percentage points. The respective 95% video-bootstrap intervals were [14.21, 19.85], [12.74, 18.05] and [0.20, 2.20] (1,000 resamples). Geometry and the ring enter together, and the methods calibrate separately. The contrast measures their combined configuration. [Supplementary comparisons](results/ovis/supplementary_pairs.csv)

**How does displacement affect matching?** Here *d* is the distance between the old and returning mask centres divided by the diagonal of the old mask’s bounding box. Each rate uses all returns in its displacement group: 3,568 for *d* < 1 and 372 for *d* ≥ 1.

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

**Does ageing the cues help?** Compared with fixed fusion, age decay reduced wrong existing-ID assignments from 145 to 58 and increased deferred returns from 1,106 to 1,818. Across all returns, the diversity bank also showed no recovery advantage over FIFO (−0.94 percentage points, 95% interval [−2.31, +0.31]). [Prespecified paired comparisons](results/ovis/paired.csv)

## Reproduce

From the repository root, use Python 3.10 or newer and a fresh output directory. The CPU smoke run generates eight clips and exercises planning, caching, calibration and evaluation with RGB descriptors.

~~~bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m decoupled_id smoke --out runs/smoke
~~~

To rebuild the three figures from the published tables, install the plotting dependency and run the figure script. [Recovery by gap length](results/ovis/figures/recovery_by_gap.svg) · [Plotting code](tools/plot_results.py)

~~~bash
python -m pip install "matplotlib>=3.7"
python tools/plot_results.py
~~~

To reproduce the OVIS tables, use the annotated training frames and the OpenAI ViT-L/14 checkpoint. The guide gives the expected input layout, checkpoint identity and commands for `plan`, `cache` and `evaluate`. [Reproduction guide](docs/reproduce.md) · [OpenAI checkpoints](https://github.com/openai/CLIP/blob/main/clip/clip.py) · [OpenCLIP](https://github.com/mlfoundations/open_clip)
