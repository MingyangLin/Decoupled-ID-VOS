"""Sample within categories, then assign whole videos under the original OVIS quotas."""
from collections import Counter, defaultdict
import random

from ..data import _count_event, _read_source, _seconds, _visible


def _events_for_video(video, tracks, gaps, cap, rng):
    count = len(video["file_names"])
    by_class = defaultdict(lambda: [set() for _ in range(count)])
    for tr in tracks:
        visible = by_class[tr["category_id"]]
        for t in range(count):
            if _visible(tr, t, video["height"], video["width"]):
                visible[t].add(tr["id"])
    events = []
    before = defaultdict(Counter)
    for category, visible in sorted(by_class.items()):
        history = []
        registered = set()
        for instances in visible:
            registered = registered | instances
            history.append(registered)
        # Always screen the optional long gap; only requested gaps enter replay.
        for gap in sorted(set(gaps) | {30}):
            pool = []
            for t0 in range(count - gap):
                if not visible[t0]:
                    continue
                tq = t0 + gap
                old = history[t0]
                query = visible[tq]
                returned = len(old & query)
                new = len(query) - returned
                absent = len(old) - returned
                event = dict(video_id=video["id"], category_id=category, t0=t0, tq=tq,
                             gap=gap, gap_seconds=_seconds(video, t0, tq), n_old=returned,
                             n_new=new, n_absent=absent, competing=len(query) >= 2,
                             replacement=bool(new and absent), empty=not query)
                pool.append(event)
                _count_event(before[gap], event)
            if gap in gaps:
                events.extend(sorted(rng.sample(pool, min(cap, len(pool))), key=lambda e: e["t0"]))
    return events, before


def _split(pools, sizes, min_new, min_competition, rng):
    available = sorted(k for k, v in pools.items() if v)
    rng.shuffle(available)
    if sum(sizes.values()) > len(available):
        raise ValueError(f"requested {sum(sizes.values())} videos; only {len(available)} have eligible events")
    compete = {k for k in available if any(e["competing"] for e in pools[k])}
    if min_competition > min(len(compete), sizes["test"]):
        raise ValueError(f"need {min_competition} competing test videos; available {len(compete)}, test slots {sizes['test']}")
    new = {k: sum(e["n_new"] for e in pools[k]) for k in available}
    cal = []
    remaining_competition = len(compete)

    def take_cal(k):
        nonlocal remaining_competition
        if k in compete and remaining_competition <= min_competition:
            return False
        cal.append(k)
        remaining_competition -= int(k in compete)
        return True

    total_new = 0
    for k in sorted(available, key=new.get, reverse=True):
        if total_new >= min_new or len(cal) == sizes["cal"]:
            break
        if take_cal(k):
            total_new += new[k]
    if total_new < min_new:
        raise ValueError(f"calibration quota needs {min_new} new candidates; maximum {total_new} with reserved test coverage")
    for k in available:
        if len(cal) >= sizes["cal"]:
            break
        if k not in cal:
            take_cal(k)
    available = [k for k in available if k not in cal]
    test = [k for k in available if k in compete][:min_competition]
    available = [k for k in available if k not in test]
    fill = sizes["test"] - len(test)
    test += available[:fill]
    dev = available[fill:fill + sizes["dev"]]
    return {"dev": sorted(dev), "cal": sorted(cal), "test": sorted(test)}


def plan(annotations, *, gaps=(1, 5, 15), seed=2026, per_stratum=3, split_sizes=None,
         min_cal_new=30, min_test_competing=40):
    """Sample fixed windows first, then assign whole videos using annotation-only quotas."""
    sizes = dict(split_sizes) if split_sizes is not None else dict(dev=3, cal=30, test=100)
    gaps = sorted(set(gaps))
    if set(sizes) != {"dev", "cal", "test"} or any(n < 0 for n in sizes.values()):
        raise ValueError("split_sizes must specify nonnegative dev, cal and test video counts")
    if not gaps or min(gaps) <= 0 or per_stratum <= 0 or min(min_cal_new, min_test_competing) < 0:
        raise ValueError("gaps and per_stratum must be positive and quotas nonnegative")
    digest, videos, tracks = _read_source(annotations)
    pools, eligible = {}, {}
    for vid, video in sorted(videos.items()):
        rng = random.Random(f"{seed}/video/{vid}")
        pools[vid], eligible[vid] = _events_for_video(video, tracks[vid], gaps, per_stratum, rng)
    splits = _split(pools, sizes, min_cal_new, min_test_competing, random.Random(seed))
    events, counts = [], {}
    screened = {}
    for gap in sorted(set(gaps) | {30}):
        overall = Counter()
        for buckets in eligible.values():
            overall.update(buckets.get(gap, {}))
        screened[str(gap)] = dict(overall, videos=sum(bool(b.get(gap)) for b in eligible.values()))
    for split, ids in splits.items():
        after = Counter()
        before = Counter()
        by_gap = defaultdict(Counter)
        for vid in ids:
            for gap in gaps:
                before.update(eligible[vid].get(gap, {}))
            for e in pools[vid]:
                events.append(dict(e, split=split))
                _count_event(after, e)
                _count_event(by_gap[str(e["gap"])], e)
        counts[split] = {"videos": len(ids), "before_sampling": dict(before),
                         "after_sampling": dict(after), "by_gap": dict(by_gap),
                         "competition_videos": sum(any(e["competing"] for e in pools[v]) for v in ids)}
    return dict(version=1, annotation_sha256=digest, seed=seed, gaps=gaps, per_stratum=per_stratum,
                splits=splits, events=events, counts=counts, screened_by_gap=screened, time_unit="annotation_step",
                min_cal_new=min_cal_new, min_test_competing=min_test_competing)
