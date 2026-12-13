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
    options = dict(gaps=args.gaps, seed=args.seed, per_stratum=args.per_stratum)
    values = vars(args)
    sizes = {k: values[k] for k in ("dev", "cal", "test") if values[k] is not None}
    quotas = {k: values[k] for k in ("min_cal_new", "min_test_competing") if values[k] is not None}
    if args.experiment == "B":
        from .B.sampling import plan

        if sizes or quotas:
            raise ValueError("B uses locked video splits. Split sizes and quotas apply only to A.")
        source = args.splits_from or Path("configs/ovis_splits.json")
        options["splits"] = _read(source).get("splits")
    else:
        from .A.sampling import plan

        if args.splits_from:
            raise ValueError("--splits-from applies only to experiment B")
        if sizes:
            options["split_sizes"] = {"dev": 3, "cal": 30, "test": 100} | sizes
        options.update(quotas)
    manifest = plan(args.annotations, **options)
    _write(args.out, manifest)
    print(json.dumps(manifest["counts"], indent=2))
    print(f"Locked events: {args.out}")


def _cache(args):
    from .data import cache, experiment_for
    manifest = _read(args.plan)
    experiment_for(manifest, args.experiment)
    if args.out.exists():
        raise FileExistsError(f"Choose a new cache path: {args.out}")
    cache(args.annotations, args.frames, manifest, args.out,
          encoder=args.encoder, weights=args.weights, device=args.device,
          batch_size=args.batch_size, workers=args.workers)
    print(f"Feature cache: {args.out}")


def _evaluate(plan_path, cache_path, out, seed, bootstrap, *, experiment="A"):
    from .data import experiment_for, load_cache
    from .evaluation import run_evaluation
    manifest = _read(plan_path)
    experiment_for(manifest, experiment)
    features = load_cache(cache_path)
    run_evaluation(manifest, features, out, seed=seed, bootstrap=bootstrap, experiment=experiment)
    print(f"Results: {out / 'summary.json'}")


def main():
    from .matching import EXPERIMENTS

    parser = argparse.ArgumentParser(description=__doc__)
    steps = parser.add_subparsers(dest="command", required=True)

    plan = steps.add_parser("plan", help="Lock a video-disjoint event manifest from OVIS annotations")
    plan.add_argument("--annotations", type=Path, required=True)
    plan.add_argument("--out", type=Path, required=True)
    plan.add_argument("--experiment", choices=EXPERIMENTS, default="A")
    plan.add_argument("--splits-from", type=Path,
                      help="B only: JSON with video splits (default: configs/ovis_splits.json)")
    plan.add_argument("--dev", type=int, help="A only (default: 3)")
    plan.add_argument("--cal", type=int, help="A only (default: 30)")
    plan.add_argument("--test", type=int, help="A only (default: 100)")
    plan.add_argument("--min-cal-new", type=int, help="A only (default: 30)")
    plan.add_argument("--min-test-competing", type=int, help="A only (default: 40)")
    plan.add_argument("--per-stratum", type=int, default=3)
    plan.add_argument("--gaps", type=int, nargs="+", default=[1, 5, 15])
    plan.add_argument("--seed", type=int, default=2026)
    plan.set_defaults(run=_plan)

    cache = steps.add_parser("cache", help="Encode only the frames required by the manifest")
    cache.add_argument("--experiment", choices=EXPERIMENTS, help="Must match the manifest if given")
    cache.add_argument("--annotations", type=Path, required=True)
    cache.add_argument("--frames", type=Path, required=True)
    cache.add_argument("--plan", type=Path, required=True)
    cache.add_argument("--out", type=Path, required=True)
    cache.add_argument("--encoder", choices=("openclip",), default="openclip")
    cache.add_argument("--weights", required=True, help="Pretrained OpenCLIP tag or local checkpoint path")
    cache.add_argument("--device", default="cuda")
    cache.add_argument("--batch-size", type=int, default=8)
    cache.add_argument("--workers", type=int, default=4,
                       help="CPU threads for frame reads and per-frame mask pooling")
    cache.set_defaults(run=_cache)

    evaluate = steps.add_parser("evaluate", help="Calibrate on cal videos and report on test videos")
    evaluate.add_argument("--plan", type=Path, required=True)
    evaluate.add_argument("--cache", type=Path, required=True)
    evaluate.add_argument("--out", type=Path, required=True)
    evaluate.add_argument("--bootstrap", type=int, default=1000)
    evaluate.add_argument("--seed", type=int, default=2026, help="Bootstrap seed")
    evaluate.add_argument("--experiment", choices=EXPERIMENTS, default="A",
                          help="A: category-guided (default), B: independent whole-frame protocol")
    evaluate.set_defaults(run=lambda a: _evaluate(a.plan, a.cache, a.out, a.seed, a.bootstrap,
                                                   experiment=a.experiment))

    args = parser.parse_args()
    if min(getattr(args, "batch_size", 1), getattr(args, "workers", 1)) < 1 or getattr(args, "bootstrap", 1) < 0:
        parser.error("batch-size and workers must be positive; bootstrap must be nonnegative")
    try:
        args.run(args)
    except (ValueError, OSError) as error:
        parser.exit(2, f"{error}\n")
