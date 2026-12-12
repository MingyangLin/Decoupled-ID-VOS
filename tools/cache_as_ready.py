"""Cache complete OVIS clips as they arrive and optionally evaluate the merged cache."""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from PIL import Image, ImageFile
import torch

if (Path.cwd() / "decoupled_id" / "data.py").is_file():
    sys.path.insert(0, str(Path.cwd()))
from decoupled_id import data, features, matching

ImageFile.LOAD_TRUNCATED_IMAGES = False


def log(message):
    print(message, flush=True)


def read_raw(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(2 ** 20), b""):
            h.update(chunk)
    return h.hexdigest()


def requirements(plan, annotation, root):
    digest, source, tracks = data._read_source(annotation)
    if digest != plan["annotation_sha256"]:
        raise ValueError("annotation SHA-256 differs from plan")
    del tracks
    Q, last = defaultdict(set), {}
    for event in plan["events"]:
        vid = event["video_id"]
        last[vid] = max(last.get(vid, -1), event["t0"])
        Q[vid].add(event["tq"])
    split_ids = [v for s in plan["splits"].values() for v in s]
    if len(set(split_ids)) != len(split_ids) or set(split_ids) != set(last):
        raise ValueError("plan split membership disagrees with event videos")
    paths, sizes = {}, {}
    for vid in last:
        v = source[vid]
        indices = sorted(set(range(last[vid] + 1)) | Q[vid])
        paths[vid] = {k: data._frame_path(root, v["file_names"][k]) for k in indices}
        sizes[vid] = (v["width"], v["height"])
    return paths, sizes


def subplan(parent, ids, parent_digest):
    own = set(ids)
    return dict(version=parent["version"], annotation_sha256=parent["annotation_sha256"],
                parent_plan_digest=parent_digest, seed=parent["seed"],
                splits={s: [v for v in seq if v in own] for s, seq in parent["splits"].items()},
                events=[e for e in parent["events"] if e["video_id"] in own])


def stamps(files):
    result = []
    try:
        for p in files.values():
            info = p.stat()
            if info.st_size == 0:
                return None
            result.append((info.st_size, info.st_mtime_ns))
    except FileNotFoundError:
        return None
    return tuple(result)


def decode_check(files, size):
    for p in files.values():
        with Image.open(p) as image:
            if image.size != size:
                raise OSError(f"image dimensions changed for {p}")
            image.load()


def partname(ids):
    return "part-" + "_".join(str(v) for v in sorted(ids)) + ".pt"


def ids_from_name(path):
    return [int(x) for x in path.stem.removeprefix("part-").split("_")]


COUNTS = ("frames", "masks", "missing_appearance", "missing_environment")
SECONDS = ("extraction_seconds", "decode_seconds", "encode_seconds", "mask_pooling_seconds")
PEAKS = ("gpu_peak_allocated_bytes", "gpu_peak_reserved_bytes")
VARIABLE = {"plan_digest", "stats", "workers", *PEAKS}


def validate(raw, ids, paths, digest, config):
    m, records = raw["metadata"], raw["videos"]
    if m["version"] != 1 or m["plan_digest"] != digest or m["annotation_sha256"] != config["annotations"]:
        raise ValueError("shard format/plan/annotation mismatch")
    if (m["encoder"] != config["encoder"] or m["weights"] != config["weights"]
            or m["batch_size"] != config["batch_size"]):
        raise ValueError("shard model/checkpoint/batch differs from this run")
    if set(ids) != set(records) or len(set(ids)) != len(ids):
        raise ValueError("shard video membership mismatch")
    c = Counter()
    for v, frames in records.items():
        if set(frames) != set(paths[v]):
            raise ValueError(f"cache omits or adds frames for video {v}")
        c["frames"] += len(frames)
        for objects in frames.values():
            if len({obj["track_id"] for obj in objects}) != len(objects):
                raise ValueError("duplicate identity in cached frame")
            c["masks"] += len(objects)
            for name in ("appearance", "environment"):
                c["missing_" + name] += sum(obj[name] is None for obj in objects)
    if any(m["stats"][k] != c[k] for k in COUNTS):
        raise ValueError("shard statistics disagree with records")
    return {k: value for k, value in m.items() if k not in VARIABLE}


@contextmanager
def exclusive(folder):
    with (folder / ".lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if lock.tell() == 0:
                lock.write(b"\0")
                lock.flush()
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def execute(a):
    plan = json.loads(a.plan.read_bytes())
    parent_digest = data.plan_digest(plan)
    paths, sizes = requirements(plan, a.annotations, a.frames.resolve(strict=True))
    checkpoint = Path(a.weights)
    weights = (dict(file=checkpoint.name, sha256=file_hash(checkpoint))
               if checkpoint.is_file() else {"tag": a.weights})
    config = dict(annotations=plan["annotation_sha256"], full_plan=parent_digest,
                  weights=weights, encoder=a.encoder, device=a.device, batch_size=a.batch_size,
                  workers=a.workers, data_code=file_hash(data.__file__), features_code=file_hash(features.__file__))
    parts = a.parts_dir / data.plan_digest(config)
    parts.mkdir(parents=True, exist_ok=True)
    with exclusive(parts):
        run(a, plan, parent_digest, paths, sizes, config, parts)


def run(a, plan, parent_digest, paths, sizes, config, parts):
    remaining = set(paths)
    checked, seen, errors = {}, {}, {}
    common = None

    def check_part(p, ids):
        nonlocal common
        expected_digest = data.plan_digest(subplan(plan, ids, parent_digest))
        raw = read_raw(p)
        meta = validate(raw, ids, paths, expected_digest, config)
        if common is not None and common != meta:
            raise ValueError(f"incompatible shard metadata in {p}")
        common = meta
        return raw

    for part in sorted(parts.glob("part-*.pt")):
        ids = ids_from_name(part)
        if not set(ids) <= remaining:
            raise ValueError("overlapping/unknown video membership in saved shards")
        check_part(part, ids)
        remaining.difference_update(ids)
    log(f"resume {len(paths)-len(remaining)}/{len(paths)} videos; shards {parts}")
    last_progress = time.monotonic()
    wait_info = 0.0
    while remaining:
        now = time.monotonic()
        ready = []
        for v in sorted(remaining):
            current = stamps(paths[v])
            previous = seen.get(v)
            if not current:
                seen.pop(v, None)
                continue
            if previous is None or previous[0] != current:
                seen[v] = (current, now)
                errors.pop(v, None)
            elif now-previous[1] >= a.stable_seconds and now >= errors.get(v, (0, ""))[0]:
                ready.append(v)
        # First ready video can start immediately. Later passes naturally collect
        # the videos received during GPU extraction; cap peak CPU memory per shard.
        ids = []
        for v in ready:
            try:
                decode_check(paths[v], sizes[v])
                if stamps(paths[v]) != seen[v][0]:
                    raise OSError("files changed during verification")
            except (OSError, SyntaxError) as exc:
                msg = str(exc)
                if v not in errors or errors[v][1] != msg:
                    log(f"video {v}: incomplete image, retrying: {msg}")
                errors[v] = (now+max(3, a.stable_seconds), msg)
                continue
            ids.append(v)
            if len(ids) >= a.shard_videos:
                break
        if not ids:
            if a.idle_timeout and now-last_progress > a.idle_timeout:
                raise TimeoutError(f"no ready video for {a.idle_timeout}s; pending {sorted(remaining)}, errors {errors}")
            if now-wait_info >= 45:
                log(f"waiting for frames: {len(remaining)} videos pending, {len(seen)} fully present")
                wait_info = now
            time.sleep(a.poll_seconds)
            continue
        subset = subplan(plan, ids, parent_digest)
        part = parts / partname(ids)
        staging = part.with_suffix(".building")
        log(f"formal cache start {ids} ({sum(len(paths[v]) for v in ids)} frames)")
        try:
            data.cache(a.annotations, a.frames, subset, staging, encoder=a.encoder, weights=a.weights,
                       device=a.device, batch_size=a.batch_size, workers=a.workers)
        except (OSError, SyntaxError) as exc:
            # Retry image-read failure only when source evidence supports it.
            # Propagate disk/checkpoint errors rather than looping on them.
            affected = set()
            for v in ids:
                try:
                    decode_check(paths[v], sizes[v])
                    if stamps(paths[v]) != seen[v][0]:
                        raise OSError("files changed during encoding")
                except (OSError, SyntaxError):
                    affected.add(v)
            if not affected:
                raise
            for v in affected:
                seen.pop(v, None)
            log(f"retry after image I/O failure in {sorted(affected)}: {exc}")
            continue
        if any(stamps(paths[v]) != seen[v][0] for v in ids):
            staging.unlink(missing_ok=True)
            for v in ids:
                seen.pop(v, None)
            continue
        check_part(staging, ids)
        os.replace(staging, part)
        remaining.difference_update(ids)
        for v in ids:
            seen.pop(v, None)
        last_progress = time.monotonic()
        log(f"cached {len(paths)-len(remaining)}/{len(paths)} videos")

    if a.frames_ready:
        log(f"waiting for verified frame completion marker {a.frames_ready}")
        since = time.monotonic()
        while not a.frames_ready.is_file():
            if a.idle_timeout and time.monotonic()-since > a.idle_timeout:
                raise TimeoutError("missing frames-ready marker")
            time.sleep(a.poll_seconds)

    videos, totals, peak, shard_ids, workers = {}, Counter(), {}, [], []
    for part in sorted(parts.glob("part-*.pt")):
        ids = ids_from_name(part)
        raw = check_part(part, ids)
        if set(ids) & videos.keys():
            raise ValueError("duplicate video in final merge")
        videos.update(raw["videos"])
        m = raw["metadata"]
        for key in COUNTS+SECONDS:
            totals[key] += m["stats"][key]
        for key in PEAKS:
            if key in m:
                peak[key] = max(m[key], peak.get(key, 0))
        workers.append(m["workers"])
        shard_ids.append(ids)
    if set(videos) != set(paths):
        raise ValueError("incomplete video set at final merge")
    stats = dict(totals)
    stats["frames_per_second"] = totals["frames"]/totals["extraction_seconds"] if totals["extraction_seconds"] else None
    for n in ("appearance", "environment"):
        stats["missing_"+n+"_fraction"] = totals["missing_"+n]/totals["masks"] if totals["masks"] else None
    final = dict(common, **peak, workers=max(workers), plan_digest=parent_digest, stats=stats,
                 stream_cache={"shard_video_ids": shard_ids, "workers_per_shard": workers,
                               "timing": "sum of formal extraction phases, excluding waiting and reloads",
                               "source_code": [config["data_code"], config["features_code"]]})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=a.out.parent, suffix=".pt.tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        torch.save({"videos": videos, "metadata": final}, tmp)
        os.replace(tmp, a.out)
    finally:
        tmp.unlink(missing_ok=True)
    log(f"merged {totals['frames']} frames, {len(videos)} videos into {a.out}")
    del videos, raw
    if a.evaluate_out:
        subprocess.run([sys.executable, "-m", "decoupled_id", "evaluate",
                        "--experiment", a.experiment, "--plan", str(a.plan),
                        "--cache", str(a.out), "--out", str(a.evaluate_out), "--seed", str(a.seed),
                        "--bootstrap", str(a.bootstrap)], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("annotations", "frames", "plan", "out", "parts-dir"):
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--weights", required=True, help="pretrained OpenCLIP checkpoint path or tag")
    p.add_argument("--encoder", choices=("openclip",), default="openclip")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--shard-videos", type=int, default=8)
    p.add_argument("--stable-seconds", type=float, default=2)
    p.add_argument("--poll-seconds", type=float, default=2)
    p.add_argument("--idle-timeout", type=float, default=3600, help="without a completed video shard; 0 disables")
    p.add_argument("--frames-ready", type=Path, help="optional upstream completion marker before final merge/evaluate")
    p.add_argument("--evaluate-out", type=Path, help="run evaluation after merging shards into a cache")
    p.add_argument("--experiment", choices=matching.EXPERIMENTS, default="A",
                   help="experiment for --evaluate-out (default: A). Does not change cached descriptors")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--bootstrap", type=int, default=1000)
    a = p.parse_args()
    if min(a.batch_size, a.workers, a.shard_videos) < 1 or a.stable_seconds < 2 or a.poll_seconds <= 0:
        p.error("positive batch/worker/shard caps, --stable-seconds >=2, --poll-seconds >0 required")
    execute(a)


if __name__ == "__main__":
    main()
