"""Command line: fitproof demo | ask | design | benchmark"""
from __future__ import annotations

import argparse
import json

import numpy as np

from .clip import default_knowledge, design_from_knowledge
from .engine import estimate_fit, run_agent, sample_true_object, value_of_information
from .export import write_outputs


def _knowledge_from_args(args) -> dict:
    knowledge = default_knowledge()
    for item in getattr(args, "measured", []) or []:
        name, _, value = item.partition("=")
        if name not in knowledge:
            raise SystemExit(f"unknown dimension: {name} "
                             f"(choose from {', '.join(knowledge)})")
        knowledge[name] = knowledge[name].collapsed(float(value))
    return knowledge


def cmd_ask(args) -> int:
    knowledge = _knowledge_from_args(args)
    rng = np.random.default_rng(args.seed)
    current, options = value_of_information(knowledge, n=args.samples, rng=rng)
    print(f"Predicted fit probability now: {current:.1%} "
          f"({args.samples} simulated worlds)")
    if current >= args.threshold:
        print(f"At/above threshold {args.threshold:.0%} - print it.")
        return 0
    print("Expected gain from measuring one dimension:")
    for opt in options:
        print(f"  {opt.name:22s} -> {opt.expected_probability_after:.1%} "
              f"(gain {opt.expected_gain:+.1%}, cost {opt.cost:g})")
    if options:
        print(f"Next best measurement: {options[0].name}")
    return 0


def cmd_design(args) -> int:
    knowledge = _knowledge_from_args(args)
    rng = np.random.default_rng(args.seed)
    estimate = estimate_fit(knowledge, n=args.samples, rng=rng)
    design = design_from_knowledge(knowledge)
    report = {
        "predicted_fit_probability": round(estimate.probability, 4),
        "per_constraint_pass_rate": {
            k: round(v, 4) for k, v in estimate.per_constraint.items()},
        "measured": [n for n, d in knowledge.items() if d.measured],
        "belief_intervals": {
            n: [d.low, d.high] for n, d in knowledge.items()},
        "note": "Simulation estimate under stated priors; not a guarantee.",
    }
    paths = write_outputs(design, report, args.out)
    print(json.dumps({"design": design.as_dict(), **report,
                      "files": paths}, indent=2))
    return 0


def cmd_demo(args) -> int:
    """One simulated object, agent asks measurements until confident."""
    rng = np.random.default_rng(args.seed)
    true = sample_true_object(rng)
    print("Simulated true object (hidden from the agent):")
    for name, value in true.items():
        print(f"  {name:22s} {value:.3f}")
    run = run_agent(true, strategy="voi", threshold=args.threshold,
                    seed=args.seed)
    print(f"\nAgent asked for: {run.measurements_asked or 'nothing'}")
    print(f"Predicted fit probability: {run.predicted_probability:.1%}")
    if run.declined:
        print("Agent DECLINED: cannot reach confidence - honest no-print.")
    else:
        print(f"Printed. Actual fit: {'YES' if run.actual_fit else 'NO'}")
        print(f"Design: {run.design}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fitproof",
        description="FitProof AI - measure only what matters, "
                    "predict fit before printing.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="which measurement is worth taking?")
    p_ask.add_argument("--measured", action="append", default=[],
                       metavar="NAME=VALUE",
                       help="e.g. --measured pipe_diameter=32.1")
    p_ask.add_argument("--threshold", type=float, default=0.95)
    p_ask.add_argument("--samples", type=int, default=8000)
    p_ask.add_argument("--seed", type=int, default=42)
    p_ask.set_defaults(func=cmd_ask)

    p_design = sub.add_parser("design", help="write clip.scad + fit_report.json")
    p_design.add_argument("--measured", action="append", default=[],
                          metavar="NAME=VALUE")
    p_design.add_argument("--out", default="out")
    p_design.add_argument("--samples", type=int, default=8000)
    p_design.add_argument("--seed", type=int, default=42)
    p_design.set_defaults(func=cmd_design)

    p_demo = sub.add_parser("demo", help="simulated object, full agent loop")
    p_demo.add_argument("--threshold", type=float, default=0.95)
    p_demo.add_argument("--seed", type=int, default=7)
    p_demo.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
