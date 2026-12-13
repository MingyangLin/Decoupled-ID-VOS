"""Post hoc analyses for both experiments from frozen candidate decisions."""

import argparse
import json
from pathlib import Path

import numpy as np

from .data import experiment_for, plan_digest
from .evaluation import (
    GROUPS, METRICS, NEW, OLD, PAIRS, _csv, _events_by_split, _finite, _interval,
    _ratio, read_event_counts,
)


# Keep exploratory contrasts separate from the primary paired.csv.
CONTRASTS = PAIRS + (
    ("fixed", "diversity"), ("decay", "diversity"), ("fixed", "iou"),
    ("fifo", "last"), ("diversity", "last"),
)
FILES = ("sensitivity.csv", "sensitivity_pairs.csv")


def _aggregations(num, den, video, n_videos, *, include_macro):
    """Yield per-video additive terms. Resample videos before taking each ratio."""
    def pool(values):
        totals = np.zeros((n_videos, values.shape[1]), dtype=values.dtype)
        np.add.at(totals, video, values)
        return totals

    vn, vd = pool(num), pool(den)
    yield "candidate_micro", vn, vd
    if include_macro:
        # Average only defined event rates, retaining each event's parent video.
        yield "event_macro", pool(np.nan_to_num(_ratio(num, den))), pool((den > 0).astype(int))
        # A video rate pools candidates within the video before division.
        yield "video_macro", np.nan_to_num(_ratio(vn, vd)), (vd > 0).astype(int)


def _tables(events, counts, groups, seed, bootstrap):
    keys = sorted(events)
    videos, video = np.unique([k[0] for k in keys], return_inverse=True)
    cube = np.stack([counts[k] for k in keys])
    # Count returning query objects, not all masks or all IDs in the bank.
    sizes = cube[:, 0, OLD].sum(axis=-1)
    strata = {
        "all": np.ones(len(keys), dtype=bool),
        "old_count=1-2": (sizes >= 1) & (sizes <= 2),
        "old_count=3-5": (sizes >= 3) & (sizes <= 5),
        "old_count=6+": sizes >= 6,
    }
    n = len(videos)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=bootstrap)
    rows, pairs = [], []
    for name, mask in strata.items():
        data = cube[mask]
        for metric, (numerator, denominator) in METRICS.items():
            if name != "all" and denominator == NEW:
                continue
            num = data[:, :, numerator].sum(axis=-1)
            den = data[:, :, denominator].sum(axis=-1)
            for mode, a, b in _aggregations(num, den, video[mask], n, include_macro=name == "all"):
                rates = _ratio(a.sum(axis=0), b.sum(axis=0))
                draws = _ratio(weights @ a, weights @ b)
                support = b > 0
                base = dict(stratum=name, aggregation=mode, metric=metric,
                            events=int(mask.sum()), videos=n)
                for i, group in enumerate(groups):
                    eligible = int(support[:, i].sum())
                    low, high, valid = _interval(draws[:, i], eligible)
                    rows.append(dict(**base, group=group, candidates=int(den[:, i].sum()),
                                     eligible_events=int((den[:, i] > 0).sum()),
                                     eligible_videos=eligible, units=int(b[:, i].sum()),
                                     estimate=_finite(rates[i]), ci_low=low, ci_high=high,
                                     valid_draws=valid))
                for first, second in CONTRASTS:
                    if first not in groups or second not in groups:
                        continue
                    i, j = groups.index(first), groups.index(second)
                    joint = int((support[:, i] & support[:, j]).sum())
                    low, high, valid = _interval(draws[:, i] - draws[:, j], joint)
                    pairs.append(dict(**base, comparison=f"{first}-{second}",
                                      joint_eligible_videos=joint,
                                      difference=_finite(rates[i] - rates[j]),
                                      ci_low=low, ci_high=high, valid_draws=valid))
    return rows, pairs


def write_tables(test_events, candidates, out, *, seed, bootstrap, experiment, groups=GROUPS):
    """Generate new aggregate files without changing the primary report."""
    if not test_events or not groups:
        raise ValueError("Expected test events and at least one calibrated method")
    if seed < 0 or bootstrap < 0:
        raise ValueError("Seed and bootstrap count must be nonnegative")
    for name in FILES:
        if (out / name).exists():
            raise FileExistsError(f"Choose an output directory without {name}")
    events, counts = read_event_counts(test_events, candidates, groups, experiment=experiment)
    tables = _tables(events, counts, groups, seed, bootstrap)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(FILES, tables):
        # A report with one calibrated method has no paired contrasts.
        columns = (list(rows[0]) if rows else
                   ["stratum", "aggregation", "metric", "events", "videos", "comparison",
                    "joint_eligible_videos", "difference", "ci_low", "ci_high", "valid_draws"])
        _csv(out / name, rows, columns)
    return dict(zip(FILES, map(len, tables)))


def main(experiment):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--candidates", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bootstrap", default=1000, type=int)
    parser.add_argument("--seed", default=2026, type=int)
    args = parser.parse_args()
    try:
        plan = json.loads(args.plan.read_bytes())
        experiment_for(plan, experiment)
        summary = args.candidates.with_name("summary.json")
        if summary.exists():
            metadata = json.loads(summary.read_bytes())
            if (metadata.get("experiment", "A") != experiment
                    or metadata.get("plan_sha256") != plan_digest(plan)):
                raise ValueError(f"Expected an Experiment {experiment} report matching this plan")
        result = write_tables(_events_by_split(plan)["test"], args.candidates, args.out,
                              bootstrap=args.bootstrap, seed=args.seed, experiment=experiment)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(json.dumps(result))
