"""Calibrate on disjoint videos, then evaluate the frozen operating points."""
from __future__ import annotations

import csv
import json
import tempfile
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from . import matching
from .data import EVENT_FIELDS, check_cache, experiment_for, plan_digest


# All score grids are fixed before inspecting calibration or test events.
RECOVERY_GRID = (0.05, 0.15, 0.30, 0.50, 0.65, 0.75, 0.82, 0.88, 0.92, 0.96, 0.99, 1.0)
MARGIN_GRID = (0.005, 0.02, 0.05, 0.10)
NEW_GRID = (0.0, 0.05, 0.15, 0.30, 0.50, 0.65, 0.75, 0.82, 0.88, 0.92, 0.96)
GROUPS = matching.GROUPS
PAIRS = (("diversity", "fifo"), ("decay", "fixed"))

# The first four bins partition old returns. The next three partition new
# candidates with a nonempty gallery. Empty-gallery controls are never negatives.
BINS = ("C", "W", "F", "U", "new_claimed", "new_correct", "new_deferred")
OLD = (0, 1, 2, 3)
NEW = (4, 5, 6)
METRICS = {
    "recovery": ((0,), OLD),
    "wrong_id": ((1, 2), OLD),
    "wrong_old": ((1,), OLD),
    "false_new": ((2,), OLD),
    "unresolved": ((3,), OLD),
    "coverage": ((0, 1, 2), OLD),
    "decided_error": ((1, 2), (0, 1, 2)),
    "new_claim": ((4,), NEW),
    "new_registration": ((5,), NEW),
}


def _events_by_split(plan):
    fields = EVENT_FIELDS[experiment_for(plan)]
    split_events = {"dev": [], "cal": [], "test": []}
    owners = {}
    if "splits" in plan:
        for split, videos in plan["splits"].items():
            for video in videos:
                if split not in split_events or video in owners:
                    raise ValueError(f"Invalid or overlapping split for video {video}")
                owners[video] = split
    seen = set()
    for event in plan["events"]:
        video, split = event["video_id"], event["split"]
        if "splits" in plan and video not in owners:
            raise ValueError(f"Event video {video} missing from declared splits")
        if split not in split_events or owners.setdefault(video, split) != split:
            raise ValueError(f"Invalid or overlapping split for video {video}")
        key = tuple(event[k] for k in fields)
        if key in seen or event["tq"] - event["t0"] != event["gap"] or event["gap"] <= 0:
            raise ValueError(f"Duplicate event or inconsistent gap: {key}")
        seen.add(key)
        split_events[split].append(event)
    return split_events


def _bin(track, decision, old):
    if track in old:
        if decision == track:
            return 0
        if decision == "new":
            return 2
        return 3 if decision == "defer" else 1
    if not old:
        return None
    if decision == "new":
        return 5
    return 6 if decision == "defer" else 4


def _sweep(preparations, settings):
    counts = [0] * len(BINS)
    for p, old in preparations:
        decisions = matching.decide(p, **settings)
        for tid, decision in zip(p.truth, decisions, strict=True):
            outcome = _bin(tid, decision, old)
            if outcome is not None:
                counts[outcome] += 1
    return counts


def _record(settings, counts):
    return {**settings, **dict(zip(BINS, counts, strict=True))}


def calibrate(prepared):
    """Select recovery/competition first, then new-ID threshold. Test data never enter."""
    preparations = [(p, set(p.old_ids)) for p in prepared]
    sweeps, new_sweeps = [], []
    best_key = None
    winner = None
    for rec, margin in product(RECOVERY_GRID, MARGIN_GRID):
        settings = dict(tau_rec=rec, margin=margin, tau_new=0.0)
        counts = _sweep(preparations, settings)
        sweeps.append(_record(settings, counts))
        n_old, n_new = sum(counts[:4]), sum(counts[4:])
        if n_old == 0 or n_new == 0 or 10 * counts[4] > n_new:
            continue
        rank = counts[0], -counts[1], rec, margin
        if best_key is None or rank > best_key:
            best_key, winner = rank, settings
    if n_old == 0 or n_new == 0:
        return dict(status="insufficient_calibration", n_old=n_old, n_new=n_new,
                    thresholds=None, recovery_grid=sweeps, new_grid=[])
    if winner is None:
        return dict(status="no_recovery_operating_point", thresholds=None,
                    recovery_grid=sweeps, new_grid=[])
    best_new, selected, final_counts = None, None, None
    for threshold in NEW_GRID:
        if threshold >= winner["tau_rec"]:
            continue
        settings = {**winner, "tau_new": threshold}
        counts = _sweep(preparations, settings)
        new_sweeps.append(_record(settings, counts))
        if 10 * counts[2] > sum(counts[:4]):
            continue
        rank = counts[5], -threshold
        if best_new is None or rank > best_new:
            best_new, selected, final_counts = rank, settings, counts
    result = dict(status="ok" if selected is not None else "no_new_operating_point",
                  thresholds=selected, recovery_grid=sweeps, new_grid=new_sweeps)
    if selected is not None:
        result["counts"] = dict(zip(BINS, final_counts, strict=True))
    return result


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _csv(path, rows, columns):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_event_counts(events, candidates, groups, *, experiment="A"):
    """Rebuild aligned per-event outcome counts, including events with no query masks."""
    fields = EVENT_FIELDS[experiment]

    def key(row):
        return tuple(int(row[k]) for k in fields)

    if any(("category_id" in event) != (experiment == "A") for event in events):
        raise ValueError(f"Event fields do not match experiment {experiment}")
    index = {key(event): event for event in events}
    if len(index) != len(events):
        raise ValueError("Duplicate test events")
    counts = {k: np.zeros((len(groups), len(BINS)), dtype=np.int64) for k in index}
    seen = defaultdict(dict)
    with Path(candidates).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or ("category_id" in reader.fieldnames) != (experiment == "A"):
            raise ValueError(f"Candidate table does not match experiment {experiment}")
        for row in reader:
            group = row["group"]
            if group not in groups:
                continue
            k, tid = key(row), int(row["truth_id"])
            if k not in index or tid in seen[k, group] or int(row["gap"]) != index[k]["gap"]:
                raise ValueError(f"Unexpected or duplicate candidate for {group} at {k}")
            outcome = row["outcome"]
            if outcome == "empty_gallery_control":
                seen[k, group][tid] = False
                continue
            code = BINS.index(outcome)
            seen[k, group][tid] = code in OLD
            counts[k][groups.index(group), code] += 1
    for k, event in index.items():
        ref = seen[k, groups[0]]
        n_old = sum(ref.values())
        if (n_old != event.get("n_old", n_old)
                or len(ref) - n_old != event.get("n_new", len(ref) - n_old)
                or any(seen[k, g] != ref for g in groups)):
            raise ValueError(f"Inconsistent test candidates or old/new labels at {k}")
    return index, counts


def _observed_slices(event, prepared, shared, prefix):
    gap = event["gap"]
    truth, old = set(prepared.truth), set(prepared.old_ids)
    result = ["all", f"gap={gap}"]
    if prefix in shared:
        result.append(f"common_prefix/gap={gap}")
    if not truth:
        result.append("empty_candidates")
    visibility = "old_visible" if truth & old else "all_old_absent"
    if len(truth) >= 2:
        result.extend(("competition", f"competition/gap={gap}", f"competition/{visibility}"))
    if event.get("replacement", bool(truth - old and old - truth)):
        result.extend(("replacement", f"replacement/{visibility}"))
    return result


DECISION_FIELDS = ("truth_id", "is_old", "decision", "outcome", "history_count",
                   "prototype_count", "relative_displacement", "previous_mask_iou")


def _score_test(events, cache, locked, candidate_seed, folder, *, experiment):
    # Per stratum and video, last column counts events once for each arm.
    by_video = defaultdict(lambda: defaultdict(lambda: np.zeros((len(GROUPS), len(BINS) + 1),
                                                                  dtype=np.int64)))
    geo = defaultdict(list)
    examples = []
    example_videos = defaultdict(set)
    gaps = {e["gap"] for e in events}
    fields = EVENT_FIELDS[experiment]
    candidate_fields = ("group", *fields, "gap", *DECISION_FIELDS)

    def prefix(event):
        return tuple(event[name] for name in fields[:-1])

    prefix_gaps = defaultdict(set)
    for e in events:
        prefix_gaps[prefix(e)].add(e["gap"])
    common = {prefix for prefix, seen in prefix_gaps.items() if len(gaps) >= 2 and seen == gaps}
    with (folder / "candidates.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=candidate_fields)
        writer.writeheader()
        for event, groups in matching.prepare_many(cache, events, candidate_seed, experiment=experiment):
            p0 = groups["fixed"]
            for j, tid in enumerate(p0.truth):
                for i, old_id in enumerate(p0.old_ids):
                    score = float(p0.geometry_scores[j, i])
                    if np.isfinite(score):
                        key = event["gap"], p0.geometry_ages[old_id], tid == old_id
                        geo[key].append(score)
            slices = _observed_slices(event, p0, common, prefix(event))
            vid = event["video_id"]
            for gi, group in enumerate(GROUPS):
                if locked[group]["thresholds"] is None:
                    continue
                p = groups[group]
                decisions = matching.decide(p, **locked[group]["thresholds"])
                cols = {tid: i for i, tid in enumerate(p.old_ids)}
                totals = np.zeros(len(BINS), dtype=np.int64)
                candidate_slices = defaultdict(lambda: np.zeros(len(BINS), dtype=np.int64))
                for j, (tid, decision) in enumerate(zip(p.truth, decisions, strict=True)):
                    outcome = _bin(tid, decision, cols)
                    if outcome is not None:
                        totals[outcome] += 1
                    old = tid in cols
                    row = {k: event[k] for k in (*fields, "gap")}
                    label = BINS[outcome] if outcome is not None else "empty_gallery_control"
                    row.update(group=group, truth_id=tid, is_old=old, decision=decision, outcome=label)
                    if old:
                        i = cols[tid]
                        n = p.history_counts[tid]
                        d, iou = float(p.displacements[j, i]), float(p.ious[j, i])
                        row.update(history_count=n, prototype_count=p.prototype_counts[tid],
                                   relative_displacement=d if np.isfinite(d) else "",
                                   previous_mask_iou=iou if np.isfinite(iou) else "")
                        if n > 6:
                            candidate_slices["history_gt_6"][outcome] += 1
                        if np.isfinite(d):
                            name = "displacement_ge_1" if d >= 1 else "displacement_lt_1"
                            candidate_slices[name][outcome] += 1
                        if np.isfinite(iou):
                            name = "mask_iou_zero" if iou == 0 else "mask_iou_positive"
                            candidate_slices[name][outcome] += 1
                    writer.writerow(row)
                    if label in {"W", "F", "U", "new_claimed"}:
                        sampled = example_videos[group, label]
                        if len(sampled) < 3 and vid not in sampled:
                            examples.append(row)
                            sampled.add(vid)
                for name, counts in [(s, totals) for s in slices] + list(candidate_slices.items()):
                    data = by_video[name][vid][gi]
                    data[:-1] += counts
                    data[-1] += 1
    _csv(folder / "examples.csv", examples, candidate_fields)
    geo_rows = []
    for (gap, age, positive), values in sorted(geo.items()):
        q = np.quantile(values, [0.1, 0.5, 0.9])
        geo_rows.append(dict(gap=gap, age=age, sigma=float(matching.sigma(age)),
                             same_id=positive, pairs=len(values), p10=q[0], median=q[1], p90=q[2]))
    _csv(folder / "geometry.csv", geo_rows, ("gap", "age", "sigma", "same_id", "pairs",
                                             "p10", "median", "p90"))
    return by_video


def _ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 0)


def _finite(value):
    return float(value) if np.isfinite(value) else None


def _interval(values, eligible):
    clean = values[np.isfinite(values)]
    if eligible < 2 or len(clean) < 2:
        return None, None, len(clean)
    lo, hi = np.quantile(clean, [0.025, 0.975])
    return float(lo), float(hi), len(clean)


def _tables(by_video, active_groups, bootstrap, seed):
    rows, differences = [], []
    rng = np.random.default_rng(seed)
    for name, video_data in sorted(by_video.items()):
        videos = sorted(video_data)
        cube = np.stack([video_data[vid] for vid in videos])
        size = len(videos)
        # Multinomial multiplicities are exactly sampling the same V clips V times
        # with replacement. Every method and metric gets the same draws in a slice.
        weights = rng.multinomial(size, np.full(size, 1.0 / size), size=bootstrap)
        boot = (weights @ cube.reshape(size, -1)).reshape(bootstrap, *cube.shape[1:])
        totals = cube.sum(axis=0)
        for metric, (num_fields, den_fields) in METRICS.items():
            nums, dens = totals[:, num_fields].sum(-1), totals[:, den_fields].sum(-1)
            points = _ratio(nums, dens)
            replicas = _ratio(boot[:, :, num_fields].sum(-1), boot[:, :, den_fields].sum(-1))
            support = cube[:, :, den_fields].sum(-1) > 0
            for gi, group in enumerate(GROUPS):
                if group not in active_groups:
                    continue
                count = int(support[:, gi].sum())
                lo, hi, valid = _interval(replicas[:, gi], count)
                rows.append(dict(stratum=name, group=group, metric=metric,
                                 videos=size, eligible_videos=count, events=int(totals[gi,-1]),
                                 numerator=int(nums[gi]), denominator=int(dens[gi]),
                                 estimate=_finite(points[gi]), ci_low=lo, ci_high=hi,
                                 valid_draws=valid,
                                 **dict(zip(BINS, map(int, totals[gi,:-1]), strict=True))))
            for a, b in PAIRS:
                if a not in active_groups or b not in active_groups:
                    continue
                ia, ib = GROUPS.index(a), GROUPS.index(b)
                joint = int((support[:, ia] & support[:, ib]).sum())
                # A decision-conditioned denominator can differ by method. Each
                # ratio uses its own decisions over the same sampled videos.
                delta = replicas[:, ia] - replicas[:, ib]
                lo, hi, valid = _interval(delta, min(support[:, ia].sum(), support[:, ib].sum()))
                differences.append(dict(stratum=name, comparison=f"{a}-{b}", metric=metric,
                                        videos=size, joint_eligible_videos=joint, events=int(totals[ia,-1]),
                                        numerator_a=int(nums[ia]), denominator_a=int(dens[ia]),
                                        numerator_b=int(nums[ib]), denominator_b=int(dens[ib]),
                                        difference=_finite(points[ia] - points[ib]), ci_low=lo,
                                        ci_high=hi, valid_draws=valid))
    return rows, differences


def _plot(rows, path):
    points = {(int(r["stratum"].split("=")[1]), r["group"]): r["estimate"] for r in rows
              if r["stratum"].startswith("gap=") and r["metric"] == "recovery"}
    gaps = sorted({g for g, _ in points})
    colors = ("#475569", "#92400e", "#007b83", "#6245aa", "#9d3970", "#1d56a1")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="390" viewBox="0 0 720 390">',
             '<title>Old-ID recovery by annotated-frame gap</title>',
             '<rect width="720" height="390" fill="white"/>',
             '<g font-family="sans-serif" font-size="13" fill="#1a2632">',
             '<text x="55" y="25" font-size="18">Old-ID recovery by annotated-frame gap</text>']
    for frac in (0, .25, .5, .75, 1):
        y = 315 - frac * 260
        parts.extend([f'<path d="M55 {y} H505" stroke="#d9dfe5"/>',
                      f'<text x="45" y="{y+4}" text-anchor="end">{frac:g}</text>'])
    xpos = {g: 55 + (450 * (g - gaps[0]) / (gaps[-1] - gaps[0]) if len(gaps) > 1 else 225)
            for g in gaps}
    for gap, x in xpos.items():
        parts.append(f'<text x="{x}" y="340" text-anchor="middle">{gap}</text>')
    if not gaps:
        parts.append('<text x="100" y="160">No evaluable test operating points</text>')
    for gi, group in enumerate(GROUPS):
        last = None
        for gap in gaps:
            rate = points.get((gap, group))
            if rate is None:
                last = None
                continue
            x, y = xpos[gap], 315 - 260 * rate
            if last:
                parts.append(f'<path d="M{last[0]} {last[1]} L{x} {y}" stroke="{colors[gi]}" fill="none"/>')
            parts.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{colors[gi]}"/>')
            last = x, y
        ykey = 61 + gi * 24
        parts.extend([f'<path d="M532 {ykey} h20" stroke="{colors[gi]}" stroke-width="3"/>',
                      f'<text x="559" y="{ykey+4}">{group}</text>'])
    parts.extend(['<text x="280" y="371" text-anchor="middle">Gap (annotated frames)</text>', '</g></svg>'])
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def run_evaluation(plan, cache, output: Path, *, seed, bootstrap, experiment="A"):
    """Calibrate and publish a complete report into a new or empty directory."""
    output = Path(output)
    experiment_for(plan, experiment)
    fingerprint = plan_digest(plan)
    check_cache(cache.get("metadata", {}), experiment, fingerprint)
    if bootstrap < 0 or seed < 0:
        raise ValueError("seed and bootstrap must be nonnegative")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Report directory must be new or empty: {output}")
    candidate_seed = plan.get("seed", seed)
    partitions = _events_by_split(plan)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".evaluation-") as scratch:
        folder = Path(scratch) / "report"
        folder.mkdir()
        preparations = defaultdict(list)
        for _, groups in matching.prepare_many(cache, partitions["cal"], candidate_seed, experiment=experiment):
            for group in GROUPS:
                preparations[group].append(groups[group])
        locked = {group: calibrate(preparations[group]) for group in GROUPS}
        _json(folder / "calibration.json", dict(experiment=experiment, plan_sha256=fingerprint,
              candidate_seed=candidate_seed, bootstrap_seed=seed, cap=0.1,
              candidate_grid=dict(tau_rec=RECOVERY_GRID, margin=MARGIN_GRID, tau_new=NEW_GRID),
              structure=matching.STRUCTURE_DEFAULTS, groups=locked))
        del preparations
        by_video = _score_test(partitions["test"], cache, locked, candidate_seed, folder,
                               experiment=experiment)
        active = {g for g in GROUPS if locked[g]["thresholds"] is not None}
        rows, pairs = _tables(by_video, active, bootstrap, seed)
        _csv(folder / "metrics.csv", rows,
             ("stratum", "group", "metric", "videos", "eligible_videos", "events", "numerator",
              "denominator", "estimate", "ci_low", "ci_high", "valid_draws", *BINS))
        _csv(folder / "paired.csv", pairs,
             ("stratum", "comparison", "metric", "videos", "joint_eligible_videos", "events",
              "numerator_a", "denominator_a", "numerator_b", "denominator_b", "difference",
              "ci_low", "ci_high", "valid_draws"))
        _plot(rows, folder / "recovery.svg")
        summary = dict(experiment=experiment, plan_sha256=fingerprint, candidate_seed=candidate_seed,
                       bootstrap_seed=seed, bootstrap=bootstrap,
                       cache_metadata=cache.get("metadata", {}),
                       test_events_by_gap={gap: sum(e["gap"] == gap for e in partitions["test"])
                                           for gap in plan.get("gaps", ())},
                       status={g: locked[g]["status"] for g in GROUPS},
                       split_events={k: len(v) for k, v in partitions.items()},
                       split_videos={k: len({e["video_id"] for e in v}) for k, v in partitions.items()},
                       overall=[r for r in rows if r["stratum"] == "all"],
                       comparisons=[p for p in pairs if p["stratum"] == "all"])
        if active and partitions["test"]:
            from .sensitivity import write_tables

            summary["sensitivity_rows"] = write_tables(
                partitions["test"], folder / "candidates.csv", folder, seed=seed,
                bootstrap=bootstrap, experiment=experiment, groups=tuple(g for g in GROUPS if g in active),
            )
        if not active:
            summary["evaluation_note"] = (
                "No group had an estimable calibration operating point. Test rates and paired "
                "contrasts are unavailable. See calibration.json for the counts and threshold sweeps."
            )
        _json(folder / "summary.json", summary)
        if output.is_dir():
            output.rmdir()  # Only accepts empty destinations, including concurrent writers.
        folder.rename(output)
        return summary
