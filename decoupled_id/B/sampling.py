"""Lock whole-frame OVIS events using only the shared video split and instance masks."""
from collections import Counter, defaultdict
import random

from ..data import _count_event, _read_source, _seconds, _visible, plan_digest


def _video_events(video, tracks, gaps, cap, seed):
    length = len(video["file_names"])
    visible = [set() for _ in range(length)]
    for track in tracks:
        for t in range(length):
            if _visible(track, t, video["height"], video["width"]):
                visible[t].add(track["id"])

    history, before = set(), Counter()
    pools = {gap: [] for gap in gaps}
    for t0, current in enumerate(visible):
        if not current:
            continue
        history.update(current)
        for gap in gaps:
            tq = t0 + gap
            if tq >= length:
                break
            query = visible[tq]
            old = len(history & query)
            new = len(query) - old
            absent = len(history) - old
            event = dict(
                video_id=video["id"], t0=t0, tq=tq, gap=gap,
                gap_seconds=_seconds(video, t0, tq), n_old=old, n_new=new,
                n_absent=absent, competing=len(query) >= 2,
                replacement=bool(new and absent), empty=not query,
            )
            _count_event(before, event)
            pools[gap].append(event)

    # Separate streams keep a given gap stable when other gaps are added.
    sampled = []
    for gap, pool in pools.items():
        rng = random.Random(f"{seed}/B/{video['id']}/{gap}")
        selected = rng.sample(pool, min(cap, len(pool)))
        sampled.extend(sorted(selected, key=lambda event: event["t0"]))
    return before, sampled


def plan(annotations, splits, *, gaps=(1, 5, 15), seed=2026, per_stratum=3):
    """Reuse video membership only. No sampling or reassignment based on A outcomes."""
    gaps = sorted(set(gaps))
    if not gaps or gaps[0] <= 0 or per_stratum <= 0:
        raise ValueError("gaps and per_stratum must be positive")
    if not isinstance(splits, dict) or set(splits) != {"dev", "cal", "test"}:
        raise ValueError("Expected a splits object with dev, cal and test video lists")
    if not all(isinstance(ids, list) and all(type(v) is int for v in ids)
               for ids in splits.values()):
        raise ValueError("Each split must be a list of integer video IDs")
    ids = [v for group in splits.values() for v in group]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Empty, duplicate or overlapping video membership")
    digest, videos, tracks = _read_source(annotations)
    missing = set(ids) - set(videos)
    if missing:
        raise ValueError(f"Unknown split videos: {sorted(missing)}")

    events, counts = [], {}
    for split in ("dev", "cal", "test"):
        before, after, by_gap = Counter(), Counter(), defaultdict(Counter)
        competition = 0
        for vid in splits[split]:
            eligible, selected = _video_events(videos[vid], tracks[vid], gaps, per_stratum, seed)
            if not selected:
                raise ValueError(f"No eligible whole-frame window for locked video {vid}")
            before.update(eligible)
            competition += any(e["competing"] for e in selected)
            for event in selected:
                events.append(dict(event, split=split))
                _count_event(after, event)
                _count_event(by_gap[str(event["gap"])], event)
        counts[split] = dict(videos=len(splits[split]), before_sampling=dict(before),
                             after_sampling=dict(after), competition_videos=competition,
                             by_gap={k: dict(v) for k, v in by_gap.items()})
    return dict(version=1, experiment="B", annotation_sha256=digest, seed=seed,
                splits=splits, split_sha256=plan_digest(splits), gaps=gaps,
                per_stratum=per_stratum, time_unit="annotation_step",
                sampling_unit="video_gap", events=events, counts=counts)
