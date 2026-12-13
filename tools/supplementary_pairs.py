"""Rebuild the exploratory fixed/decay versus appearance comparisons from a replay."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from decoupled_id.data import experiment_for, plan_digest
from decoupled_id.evaluation import BINS, METRICS, read_event_counts


GROUPS = ("fixed", "decay", "diversity")
OUTCOMES = ("recovery", "wrong_old", "coverage", "new_claim")


def rounded(value):
    return round(float(value), 6) if value is not None else ""


def compare_slice(name, by_video, draws, seed):
    cube = np.stack([by_video[video] for video in sorted(by_video)])
    size = len(cube)
    weights = np.random.default_rng(seed).multinomial(size, np.full(size, 1 / size), size=draws)
    for metric in OUTCOMES:
        numerator_bins, denominator_bins = METRICS[metric]
        numerators = cube[:, :, list(numerator_bins)].sum(axis=2)
        denominators = cube[:, :, list(denominator_bins)].sum(axis=2)
        if not (denominators == denominators[:, :1]).all():
            raise ValueError(f"Inconsistent denominator for {metric} in {name}")
        denominator = denominators[:, 0]
        total = int(denominator.sum())
        sample_sizes = weights @ denominator
        valid = sample_sizes > 0
        for i, group in enumerate(GROUPS[:2]):
            first, second = numerators[:, i], numerators[:, 2]
            delta = first - second
            sims = (weights[valid] @ delta) * 100 / sample_sizes[valid]
            bounds = np.percentile(sims, [2.5, 97.5]) if len(sims) else (None, None)
            yield dict(stratum=name, contrast=f"{group}-diversity", metric=metric,
                       videos=size, eligible_videos=int((denominator > 0).sum()),
                       n_a=int(first.sum()), den_a=total, n_b=int(second.sum()), den_b=total,
                       difference_pp=rounded(delta.sum() * 100 / total if total else None),
                       lo95_pp=rounded(bounds[0]), hi95_pp=rounded(bounds[1]),
                       valid_draws=int(valid.sum()), seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap", default=1000, type=int)
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    if args.bootstrap < 1 or args.seed < 0:
        parser.error("--bootstrap must be positive and --seed must be nonnegative")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    test_events = [event for event in plan["events"] if event["split"] == "test"]
    experiment = experiment_for(plan)
    summary = args.candidates.with_name("summary.json")
    if summary.exists():
        metadata = json.loads(summary.read_text(encoding="utf-8"))
        if (metadata.get("experiment", "A") != experiment
                or metadata.get("plan_sha256") != plan_digest(plan)):
            parser.error("Candidate report and event manifest do not match")
    events, counts = read_event_counts(test_events, args.candidates, GROUPS, experiment=experiment)
    gaps = sorted({event["gap"] for event in events.values()})
    if not gaps:
        parser.error("no test events in the plan")
    longest = gaps[-1]
    names = ["all", "competition", *(f"competition/gap={gap}" for gap in gaps), f"gap={longest}"]
    strata = {name: defaultdict(lambda: np.zeros((len(GROUPS), len(BINS)), dtype=np.int64))
              for name in names}
    for key, event in events.items():
        gap = event["gap"]
        selected = ["all"]
        if event["competing"]:
            selected.extend(["competition", f"competition/gap={gap}"])
        if gap == longest:
            selected.append(f"gap={longest}")
        for name in selected:
            strata[name][event["video_id"]] += counts[key]
    rows = [row for name, by_video in strata.items() if by_video
            for row in compare_slice(name, by_video, args.bootstrap, args.seed)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
