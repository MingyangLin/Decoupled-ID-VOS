"""Plan OVIS returns from annotations and cache the frames needed for replay."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image


def _read_source(path):
    raw = Path(path).read_bytes()
    obj = json.loads(raw)
    videos = {v["id"]: v for v in obj["videos"]}
    if len(videos) != len(obj["videos"]):
        raise ValueError("duplicate video ID in annotations")
    tracks = defaultdict(list)
    seen = set()
    for track in obj["annotations"]:
        if track.get("iscrowd", 0):
            continue
        vid = track["video_id"]
        if vid not in videos or (vid, track["id"]) in seen:
            raise ValueError(f"duplicate track or unknown video: {vid}, {track['id']}")
        seen.add((vid, track["id"]))
        if len(track["segmentations"]) != len(videos[vid]["file_names"]):
            raise ValueError(f"track length mismatch in video {vid}, track {track['id']}")
        tracks[vid].append(track)
    return sha256(raw).hexdigest(), videos, tracks


def _counts(encoded):
    if isinstance(encoded, list):
        return np.asarray(encoded, dtype=np.int64)
    # COCO compressed counts are signed, variable-width, and delta-coded.
    if isinstance(encoded, str):
        encoded = encoded.encode("ascii")
    values = []
    cursor = 0
    while cursor < len(encoded):
        value = shift = 0
        while True:
            if cursor >= len(encoded):
                raise ValueError("truncated mask RLE")
            digit = encoded[cursor] - 48
            cursor += 1
            if not 0 <= digit <= 63:
                raise ValueError("invalid mask RLE")
            value |= (digit & 31) << shift
            shift += 5
            if not digit & 32:
                if digit & 16:
                    value -= 1 << shift
                break
        if len(values) > 2:
            value += values[-2]
        values.append(value)
    return np.asarray(values, dtype=np.int64)


def _polygons(seg, height, width):
    try:
        from pycocotools import mask as coco
    except ImportError as exc:
        raise RuntimeError("polygon annotations require pycocotools") from exc
    polygons = seg if isinstance(seg[0], list) else [seg]
    return coco.merge(coco.frPyObjects(polygons, height, width))


def _dense(seg, height, width):
    if not isinstance(seg, dict):
        seg = _polygons(seg, height, width)
    if list(seg["size"]) != [height, width]:
        raise ValueError("mask grid differs from video dimensions")
    if not isinstance(seg["counts"], list):
        try:
            from pycocotools import mask as coco
        except ImportError:
            pass
        else:
            return coco.decode(seg).astype(bool)
    counts = _counts(seg["counts"])
    if np.any(counts < 0) or counts.sum() != height * width:
        raise ValueError("invalid COCO run lengths or image dimensions")
    values = np.arange(len(counts), dtype=np.int64) % 2
    return np.repeat(values.astype(bool), counts).reshape((height, width), order="F")


def _visible(track, index, height, width):
    seg = track["segmentations"][index]
    if not seg:
        return False
    areas = track.get("areas")
    if areas and areas[index] is not None:
        return float(areas[index]) > 0
    if isinstance(seg, dict):
        if isinstance(seg["counts"], list):
            return sum(seg["counts"][1::2]) > 0
        try:
            from pycocotools import mask as coco
        except ImportError:
            return bool(_counts(seg["counts"])[1::2].any())
        return bool(coco.area(seg))
    return bool(_dense(seg, height, width).any())


def _seconds(video, t0, tq):
    stamps = video.get("timestamps_seconds")
    if stamps is not None:
        sec = float(stamps[tq]) - float(stamps[t0])
    elif video.get("frame_indices") is not None and video.get("source_fps", 0) > 0:
        frames = video["frame_indices"]
        sec = (frames[tq] - frames[t0]) / float(video["source_fps"])
    else:
        return None
    if not math.isfinite(sec) or sec <= 0:
        raise ValueError(f"invalid source timestamps in video {video['id']}")
    return sec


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


def _count_event(counter, e):
    counter["events"] += 1
    counter["old_candidates"] += e["n_old"]
    counter["new_candidates"] += e["n_new"]
    counter["return_events"] += bool(e["n_old"])
    counter["competition_events"] += e["competing"]
    counter["replacement_events"] += e["replacement"]
    counter["empty_events"] += e["empty"]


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


def _packed_mask(mask):
    flat = mask.ravel()
    padded = np.r_[False, flat, False]
    boundaries = np.flatnonzero(padded[1:] != padded[:-1]).astype("<u4")
    return {"size": list(mask.shape), "runs": boundaries.tobytes()}


def mask_iou(mask1, mask2):
    """Exact IoU of masks in their original frame grid, using row-major runs."""
    if not isinstance(mask1, dict):
        mask1 = _packed_mask(np.asarray(mask1, dtype=bool))
    if not isinstance(mask2, dict):
        mask2 = _packed_mask(np.asarray(mask2, dtype=bool))
    if list(mask1["size"]) != list(mask2["size"]):
        raise ValueError("IoU masks must share a grid")
    a = np.frombuffer(mask1["runs"], dtype="<u4").reshape(-1, 2).astype(np.int64)
    b = np.frombuffer(mask2["runs"], dtype="<u4").reshape(-1, 2).astype(np.int64)
    if not len(a) or not len(b):
        return 0.0
    lengths = np.diff(b, axis=1).ravel()
    cumulative = np.r_[0, np.cumsum(lengths)]
    # Count occupied pixels in B before each boundary of A.
    edges = a.ravel()
    indices = np.searchsorted(b[:, 1], edges, side="right")
    sums = cumulative[indices] + np.maximum(0, edges - b[np.minimum(indices, len(b)-1), 0]) * (indices < len(b))
    inter = int(np.diff(sums.reshape(-1, 2), axis=1).sum())
    union = int(np.diff(a, axis=1).sum() + cumulative[-1] - inter)
    return inter / union if union else 0.0


def plan_digest(plan):
    return sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()



def _frame_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"frame path outside dataset: {name}")
    return path


def _box(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    h, w = mask.shape
    x0, x1 = int(cols[0]), int(cols[-1]) + 1
    y0, y1 = int(rows[0]), int(rows[-1]) + 1
    return [(x0 + x1) / (2*w), (y0 + y1) / (2*h), (x1-x0)/w, (y1-y0)/h]


def _frame_regions(video, tracks, t, size):
    from .features import aligned_mask

    h, w = video["height"], video["width"]
    items = []
    occupied = {}
    for track in tracks:
        if not _visible(track, t, h, w):
            continue
        # COCO decodes in column-major order. Keep the hot mask consumers on
        # one row-major buffer (Pillow, row-run packing and bounding boxes).
        mask = np.ascontiguousarray(_dense(track["segmentations"][t], h, w))
        if not mask.any():
            raise ValueError(f"positive annotation area with empty mask: video {video['id']}, frame {t}")
        aligned = aligned_mask(mask, size)
        cat = track["category_id"]
        if cat not in occupied:
            occupied[cat] = np.zeros_like(aligned)
        occupied[cat] |= aligned
        items.append((dict(track_id=track["id"], category_id=cat, box=_box(mask),
                           mask=_packed_mask(mask)), aligned))
    return items, occupied


def cache(annotations, frames, plan, output, *, encoder="openclip", weights=None,
          device="cuda", batch_size=8, workers=4):
    """Extract descriptors for unique prefix/query frames. Commit the file only on success."""
    import torch
    from concurrent.futures import ThreadPoolExecutor
    from .features import RGBSmoke, OpenCLIP, content_mask, descriptors

    digest, videos, tracks = _read_source(annotations)
    if digest != plan.get("annotation_sha256"):
        raise ValueError("annotation SHA-256 differs from the event plan")
    if min(batch_size, workers) <= 0:
        raise ValueError("batch_size and workers must be positive")
    if encoder == "rgb-smoke":
        model = RGBSmoke()
    elif encoder == "openclip":
        model = OpenCLIP(weights, device)
    else:
        raise ValueError(f"unknown encoder {encoder}")
    root = Path(frames).resolve(strict=True)
    prefix, queries = {}, defaultdict(set)
    for event in plan["events"]:
        vid = event["video_id"]
        prefix[vid] = max(prefix.get(vid, -1), event["t0"])
        queries[vid].add(event["tq"])
    keys = [(vid, t) for vid in sorted(prefix)
            for t in sorted(set(range(prefix[vid] + 1)) | queries[vid])]
    stats = dict(frames=len(keys), masks=0, missing_appearance=0, missing_environment=0)
    result = {v: {} for v in prefix}
    content = {vid: content_mask((videos[vid]["width"], videos[vid]["height"]), model.size)
               for vid in prefix}
    for region in content.values():
        region.setflags(write=False)

    def read(key):
        vid, t = key
        video = videos[vid]
        path = _frame_path(root, video["file_names"][t])
        with Image.open(path) as im:
            if im.size != (video["width"], video["height"]):
                raise ValueError(f"image and annotation dimensions differ: {path}")
            return im.convert("RGB")

    def describe(key, feature_map):
        vid, t = key
        items, occupied = _frame_regions(videos[vid], tracks[vid], t, model.size)
        records = []
        for record, foreground in items:
            appearance, environment = descriptors(
                feature_map, foreground, occupied[record["category_id"]], content[vid])
            for name, vec in (("appearance", appearance), ("environment", environment)):
                record[name] = None if vec is None else vec.astype("<f4").tobytes()
            records.append(record)
        return records

    used_workers = min(batch_size, workers, max(1, len(keys)))
    uses_cuda = encoder == "openclip" and model.device.type == "cuda"
    if uses_cuda:
        torch.cuda.synchronize(model.device)
        torch.cuda.reset_peak_memory_stats(model.device)
    decode_seconds = encode_seconds = pooling_seconds = 0.0
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=used_workers) as pool:
        for start in range(0, len(keys), batch_size):
            batch = keys[start:start + batch_size]
            begin = perf_counter()
            images = list(pool.map(read, batch))
            decoded = perf_counter()
            maps = model.encode(images)
            encoded = perf_counter()  # encode() returns host-resident maps.
            for (vid, t), records in zip(batch, pool.map(describe, batch, maps)):
                result[vid][t] = records
                stats["masks"] += len(records)
                for branch in ("appearance", "environment"):
                    stats["missing_" + branch] += sum(r[branch] is None for r in records)
            decode_seconds += decoded - begin
            encode_seconds += encoded - decoded
            pooling_seconds += perf_counter() - encoded
            del images, maps
    seconds = perf_counter() - started
    stats["extraction_seconds"] = seconds
    stats["frames_per_second"] = len(keys) / seconds if seconds else None
    stats.update(decode_seconds=decode_seconds, encode_seconds=encode_seconds,
                 mask_pooling_seconds=pooling_seconds)
    meta = dict(model.metadata, version=1, plan_digest=plan_digest(plan), annotation_sha256=digest,
                batch_size=batch_size, workers=used_workers,
                stats=stats, storage_dtype="float32", geometry="aspect-preserving letterbox",
                erosion_radius_px=1, dilation_radius_px=4, morphology_grid="encoder input pixels",
                ring_exclusion="all visible masks of the requested class and letterbox padding")
    if uses_cuda:
        meta["gpu"] = torch.cuda.get_device_name(model.device)
        meta["gpu_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(model.device)
        meta["gpu_peak_reserved_bytes"] = torch.cuda.max_memory_reserved(model.device)
    for branch in ("appearance", "environment"):
        stats[f"missing_{branch}_fraction"] = (stats[f"missing_{branch}"] / stats["masks"]
                                                if stats["masks"] else None)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".pt.tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save({"metadata": meta, "videos": result}, tmp_path)
        os.replace(tmp_path, output)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_cache(path):
    """Load data-only cache and expose compact masks and normalized NumPy descriptors."""
    import torch

    result = torch.load(path, map_location="cpu", weights_only=True)
    if result.get("metadata", {}).get("version") != 1:
        raise ValueError("unsupported feature cache version")
    for frames in result["videos"].values():
        for records in frames.values():
            for record in records:
                for name in ("appearance", "environment"):
                    if record[name] is not None:
                        record[name] = np.frombuffer(record[name], dtype="<f4")
    return result


