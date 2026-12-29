"""Kill-test benchmark: does value-of-information actually save measurements?

1,000 simulated objects (same prior the agent believes — calibration is
therefore a simulation-internal claim only).  Strategies compared on the
SAME objects: photos_only, random order, largest_range heuristic,
measure_all, and voi.  Kill criterion fixed before running: VOI must ask
at least 25% fewer measurements than random order while keeping a fit
rate no more than 2 points below random's.  If it fails, the mechanism
is not there and the project should pivot.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fitproof.engine import run_agent, sample_true_object  # noqa: E402

STRATEGIES = ["photos_only", "random", "largest_range", "measure_all", "voi"]


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.95)
    parser.add_argument("--mc-samples", type=int, default=2000)
    parser.add_argument("--out", default="results/benchmark.json")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    objects = [sample_true_object(rng) for _ in range(args.objects)]

    summary: dict[str, dict] = {}
    voi_predictions: list[tuple[float, bool]] = []
    for strategy in STRATEGIES:
        fits = printed = declined = 0
        measurements: list[int] = []
        predicted: list[float] = []
        for i, true in enumerate(objects):
            run = run_agent(true, strategy=strategy,
                            threshold=args.threshold,
                            mc_samples=args.mc_samples,
                            seed=args.seed * 100_003 + i)
            measurements.append(len(run.measurements_asked))
            predicted.append(run.predicted_probability)
            declined += int(run.declined)
            if run.printed:
                printed += 1
                fits += int(bool(run.actual_fit))
            if strategy == "voi" and run.printed:
                voi_predictions.append(
                    (run.predicted_probability, bool(run.actual_fit)))
        fit_rate = fits / printed if printed else 0.0
        lo, hi = wilson(fits, printed)
        summary[strategy] = {
            "objects": args.objects,
            "printed": printed,
            "declined": declined,
            "fit_rate_printed": round(fit_rate, 4),
            "fit_rate_wilson95": [round(lo, 4), round(hi, 4)],
            "overall_success_rate": round(fits / args.objects, 4),
            "mean_measurements": round(float(np.mean(measurements)), 3),
            "mean_predicted_probability": round(float(np.mean(predicted)), 4),
        }

    # Calibration of VOI predictions: predicted bin vs actual fit rate.
    bins = []
    for low, high in [(0.5, 0.7), (0.7, 0.8), (0.8, 0.9),
                      (0.9, 0.95), (0.95, 1.001)]:
        in_bin = [(p, f) for p, f in voi_predictions if low <= p < high]
        if in_bin:
            bins.append({
                "predicted_range": [low, round(min(high, 1.0), 3)],
                "count": len(in_bin),
                "mean_predicted": round(float(np.mean([p for p, _ in in_bin])), 4),
                "actual_fit_rate": round(float(np.mean([f for _, f in in_bin])), 4),
            })

    voi, rnd = summary["voi"], summary["random"]
    fewer = 1.0 - voi["mean_measurements"] / rnd["mean_measurements"]
    kill_pass = (fewer >= 0.25
                 and voi["fit_rate_printed"] >= rnd["fit_rate_printed"] - 0.02)
    result = {
        "config": {"objects": args.objects, "seed": args.seed,
                   "threshold": args.threshold,
                   "mc_samples_per_decision": args.mc_samples,
                   "note": "Simulated objects from the agent's own prior; "
                           "physical proof needs printer + calipers."},
        "strategies": summary,
        "voi_calibration_bins": bins,
        "kill_test": {
            "criterion": "VOI >=25% fewer measurements than random, "
                         "fit rate within 2 points of random",
            "measurements_saved_vs_random": round(fewer, 4),
            "passed": bool(kill_pass),
        },
    }

    print(f"{'strategy':15s} {'fit%':>7s} {'95% CI':>15s} "
          f"{'meas':>6s} {'declined':>9s} {'pred%':>7s}")
    for name, s in summary.items():
        ci = f"{s['fit_rate_wilson95'][0]:.3f}-{s['fit_rate_wilson95'][1]:.3f}"
        print(f"{name:15s} {s['fit_rate_printed'] * 100:6.1f}% {ci:>15s} "
              f"{s['mean_measurements']:6.2f} {s['declined']:9d} "
              f"{s['mean_predicted_probability'] * 100:6.1f}%")
    print("\nVOI calibration (predicted -> actual):")
    for b in bins:
        print(f"  {b['predicted_range']} n={b['count']:4d} "
              f"predicted {b['mean_predicted']:.3f} actual {b['actual_fit_rate']:.3f}")
    print(f"\nKill test: VOI saved {fewer:.1%} of measurements vs random; "
          f"{'PASSED' if kill_pass else 'FAILED'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0 if kill_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
