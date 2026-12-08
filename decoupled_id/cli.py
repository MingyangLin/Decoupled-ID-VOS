"""Command-line entry points for planning, caching and replaying the probe."""

import argparse
import json
import os
import tempfile
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, record):
    if path.exists():
        raise FileExistsError(f"Choose a new plan path: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            json.dump(record, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
        except BaseException:
            f.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _plan(args):
    from .data import plan
    manifest = plan(args.annotations, gaps=args.gaps, seed=args.seed,
                    per_stratum=args.per_stratum,
                    split_sizes={"dev": args.dev, "cal": args.cal, "test": args.test},
                    min_cal_new=args.min_cal_new, min_test_competing=args.min_test_competing)
    _write(args.out, manifest)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Locked events: {args.out}")


def _cache(args):
    from .data import cache
    if args.out.exists():
        raise FileExistsError(f"Choose a new cache path: {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cache(args.annotations, args.frames, _read(args.plan), args.out,
          encoder=args.encoder, weights=args.weights, device=args.device,
          batch_size=args.batch_size, workers=args.workers)
    print(f"Feature cache: {args.out}")


def _evaluate(plan_path, cache_path, out, seed, bootstrap):
    from .data import load_cache, plan_digest
    from .evaluation import run_evaluation
    from .matching import self_check
    manifest = _read(plan_path)
    features = load_cache(cache_path)
    if features["metadata"].get("plan_digest") != plan_digest(manifest):
        raise ValueError("The feature cache belongs to a different event manifest.")
    print("Controlled matching checks:", json.dumps(self_check()))
    run_evaluation(manifest, features, out, seed=seed, bootstrap=bootstrap)
    print(f"Results: {out / 'summary.json'}")


def _smoke(args):
    from .data import cache, plan
    from .fixture import make_fixture
    args.out.mkdir(parents=True, exist_ok=False)
    annotations = make_fixture(args.out / "generated")
    manifest = plan(annotations, gaps=(1, 5, 15), seed=args.seed, per_stratum=3,
                    split_sizes={"dev": 1, "cal": 3, "test": 4},
                    min_cal_new=1, min_test_competing=1)
    plan_path = args.out / "events.json"
    cache_path = args.out / "descriptors.pt"
    _write(plan_path, manifest)
    cache(annotations, annotations.parent / "frames", manifest, cache_path, encoder=args.encoder,
          weights=args.weights, device=args.device, batch_size=args.batch_size, workers=args.workers)
    _evaluate(plan_path, cache_path, args.out / "results", args.seed, args.bootstrap)
    print("Generated-clip feasibility run completed. These are software checks.")


def _encoding(parser, default):
    parser.add_argument("--encoder", choices=("openclip", "rgb-smoke"), default=default)
    parser.add_argument("--weights", help="Pretrained OpenCLIP tag or local checkpoint path")
    parser.add_argument("--device", default="cuda" if default == "openclip" else "cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4,
                        help="CPU threads for frame reads and per-frame mask pooling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="command", required=True)

    plan = steps.add_parser("plan", help="Lock a video-disjoint event manifest from OVIS annotations")
    plan.add_argument("--annotations", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--dev", type=int, default=3)
    plan.add_argument("--cal", type=int, default=30)
    plan.add_argument("--test", type=int, default=100)
    plan.add_argument("--min-cal-new", type=int, default=30)
    plan.add_argument("--min-test-competing", type=int, default=40)
    plan.add_argument("--per-stratum", type=int, default=3)
    plan.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 15])
    plan.add_argument("--seed", type=int, default=2026)
    plan.set_defaults(run=_plan)

    cache = steps.add_parser("cache", help="Encode only the frames required by the manifest")
    cache.add_argument("--annotations", type=Path, required=True)
    cache.add_argument("--frames", type=Path, required=True)
    cache.add_argument("--plan", type=Path, required=True)
    cache.add_argument("--out", type=Path, required=True)
    _encoding(cache, "openclip")
    cache.set_defaults(run=_cache)

    evaluate = steps.add_parser("evaluate", help="Calibrate on cal videos and report on test videos")
    evaluate.add_argument("--plan", type=Path, required=True)
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--bootstrap", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=2026, help="Bootstrap seed")
    evaluate.set_defaults(run=lambda a: _evaluate(a.plan, a.cache, a.out, a.seed, a.bootstrap))

    smoke = steps.add_parser("smoke", help="Exercise the pipeline on generated OVIS-format clips")
    smoke.add_argument("--out", type=Path, required=True, help="New output directory")
    smoke.add_argument("--bootstrap", type=int, default=50)
    smoke.add_argument("--seed", type=int, default=2026)
    _encoding(smoke, "rgb-smoke")
    smoke.set_defaults(run=_smoke)
    args = parser.parse_args()
    if min(getattr(args, "batch_size", 1), getattr(args, "workers", 1)) < 1 or getattr(args, "bootstrap", 1) < 0:
        parser.error("batch-size and workers must be positive; bootstrap must be nonnegative")
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
