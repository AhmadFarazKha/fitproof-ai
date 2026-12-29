"""Monte Carlo fit simulation + value-of-information measurement choice.

The agent simulates thousands of possible true objects (and printer errors)
drawn from its belief intervals, designs for the midpoints, and estimates
the probability the printed clip actually fits.  For each unmeasured
dimension it then estimates the *expected* fit probability after measuring
that one dimension (expectation over what the measurement might reveal,
using the same simulated worlds).  The dimension with the largest expected
gain is the one worth measuring next — value of information, not guessing
and not measuring everything.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .clip import (
    CONSTRAINTS,
    DIMENSION_NAMES,
    WALL_MIN_MM,
    WALL_NOMINAL_MM,
    check_fit,
    default_knowledge,
    design_from_estimates,
    design_from_knowledge,
)
from .uncertainty import Dimension


def sample_worlds(knowledge: dict[str, Dimension], n: int,
                  rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Draw n possible true objects from the belief intervals.

    Photo dimensions: normal centred on the midpoint, sigma = width/4,
    truncated to the interval.  This is a modelling assumption, stated in
    the README; the benchmark samples true objects from the same prior, so
    calibration numbers are meaningful inside the simulation only.
    """
    worlds: dict[str, np.ndarray] = {}
    for name in DIMENSION_NAMES:
        dim = knowledge[name]
        draws = rng.normal(dim.midpoint, dim.sigma, size=n)
        worlds[name] = np.clip(draws, dim.low, dim.high)
    return worlds


def _fit_mask(estimates: dict[str, np.ndarray | float],
              worlds: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Per-constraint pass masks. ``estimates`` may be arrays (one design
    per simulated world, used for value-of-information) or scalars."""
    comp = 1.0 / (1.0 + estimates["printer_scale_error"])
    scale = (1.0 + worlds["printer_scale_error"]) * comp
    masks: dict[str, np.ndarray] = {}
    for name, spec in CONSTRAINTS.items():
        printed = (estimates[name] + spec["offset"]) * scale
        slack = printed - worlds[name]
        masks[name] = (slack >= spec["slack_low"]) & (slack <= spec["slack_high"])
    masks["wall_thickness"] = WALL_NOMINAL_MM * scale >= WALL_MIN_MM
    return masks


def _all_pass(masks: dict[str, np.ndarray]) -> np.ndarray:
    result = None
    for mask in masks.values():
        result = mask if result is None else (result & mask)
    return result


@dataclass
class FitEstimate:
    probability: float
    per_constraint: dict[str, float]
    samples: int


def estimate_fit(knowledge: dict[str, Dimension], n: int = 4000,
                 rng: np.random.Generator | None = None) -> FitEstimate:
    rng = rng or np.random.default_rng()
    worlds = sample_worlds(knowledge, n, rng)
    estimates = {name: knowledge[name].midpoint for name in DIMENSION_NAMES}
    masks = _fit_mask(estimates, worlds)
    return FitEstimate(
        probability=float(np.mean(_all_pass(masks))),
        per_constraint={k: float(np.mean(v)) for k, v in masks.items()},
        samples=n,
    )


@dataclass
class MeasurementOption:
    name: str
    expected_probability_after: float
    expected_gain: float
    cost: float

    @property
    def gain_per_cost(self) -> float:
        return self.expected_gain / self.cost


def value_of_information(knowledge: dict[str, Dimension], n: int = 4000,
                         rng: np.random.Generator | None = None,
                         ) -> tuple[float, list[MeasurementOption]]:
    """Current fit probability + expected gain of measuring each dimension.

    For candidate dimension d, every simulated world plays the role of
    "the measurement revealed this world's true value" (plus instrument
    noise): the agent redesigns with that value and fit is re-checked in
    the same world.  Averaging over worlds gives the expected fit
    probability after measuring d — before knowing what d will say.
    """
    rng = rng or np.random.default_rng()
    worlds = sample_worlds(knowledge, n, rng)
    base_estimates = {name: knowledge[name].midpoint for name in DIMENSION_NAMES}
    current = float(np.mean(_all_pass(_fit_mask(base_estimates, worlds))))

    options: list[MeasurementOption] = []
    for name in DIMENSION_NAMES:
        dim = knowledge[name]
        if dim.measured:
            continue
        noise = rng.normal(0.0, dim.measure_tolerance / 2.0, size=n)
        estimates = dict(base_estimates)
        estimates[name] = worlds[name] + noise  # redesign per revealed value
        after = float(np.mean(_all_pass(_fit_mask(estimates, worlds))))
        options.append(MeasurementOption(
            name=name,
            expected_probability_after=after,
            expected_gain=after - current,
            cost=dim.measure_cost,
        ))
    options.sort(key=lambda o: o.expected_gain, reverse=True)
    return current, options


def next_best_measurement(knowledge: dict[str, Dimension], n: int = 4000,
                          rng: np.random.Generator | None = None,
                          ) -> MeasurementOption | None:
    _, options = value_of_information(knowledge, n=n, rng=rng)
    return options[0] if options else None


@dataclass
class AgentRun:
    strategy: str
    predicted_probability: float
    measurements_asked: list[str] = field(default_factory=list)
    declined: bool = False
    printed: bool = False
    actual_fit: bool | None = None
    design: dict[str, float] | None = None


def run_agent(true: dict[str, float], strategy: str = "voi",
              threshold: float = 0.95, max_measurements: int = 5,
              mc_samples: int = 2000, seed: int | None = None,
              knowledge: dict[str, Dimension] | None = None) -> AgentRun:
    """Run one strategy against one true object.

    Strategies: ``voi`` (ask the highest-gain measurement), ``random``
    (ask in random order), ``measure_all`` (measure everything first),
    ``photos_only`` (never measure), ``largest_range`` (widest interval
    first — a simple heuristic baseline).
    The agent stops asking when predicted fit probability reaches
    ``threshold``; if it cannot get there it declines honestly instead of
    printing a part it expects to fail (predicted < 0.5 after exhausting
    measurements).
    """
    if strategy not in {"voi", "random", "measure_all", "photos_only",
                        "largest_range"}:
        raise ValueError(f"unknown strategy: {strategy}")
    rng = np.random.default_rng(seed)
    knowledge = dict(knowledge or default_knowledge())
    run = AgentRun(strategy=strategy, predicted_probability=0.0)
    random_order = list(DIMENSION_NAMES)
    rng.shuffle(random_order)

    while True:
        current, options = value_of_information(
            knowledge, n=mc_samples, rng=rng)
        run.predicted_probability = current
        if strategy == "photos_only":
            break
        if strategy != "measure_all" and current >= threshold:
            break
        if len(run.measurements_asked) >= max_measurements or not options:
            break
        if strategy == "voi":
            choice = options[0].name
        elif strategy == "random":
            choice = next(name for name in random_order
                          if not knowledge[name].measured)
        elif strategy == "largest_range":
            def _score(nm: str) -> float:
                if nm in CONSTRAINTS:
                    window = (CONSTRAINTS[nm]["slack_high"]
                              - CONSTRAINTS[nm]["slack_low"])
                else:  # printer error: 2% scale window
                    window = 0.02
                return knowledge[nm].width / window
            choice = max((o.name for o in options), key=_score)
        else:  # measure_all: fixed order, all of them
            choice = next(name for name in DIMENSION_NAMES
                          if not knowledge[name].measured)
        # The measurement reveals the true value (instrument tolerance is
        # kept in the collapsed interval, not hidden).
        knowledge[choice] = knowledge[choice].collapsed(true[choice])
        run.measurements_asked.append(choice)

    run.predicted_probability = estimate_fit(
        knowledge, n=mc_samples, rng=rng).probability
    if strategy not in {"photos_only", "measure_all"} \
            and run.predicted_probability < 0.5:
        run.declined = True
        return run
    design = design_from_knowledge(knowledge)
    run.design = design.as_dict()
    run.printed = True
    run.actual_fit = check_fit(design, true)["fits"]
    return run


def sample_true_object(rng: np.random.Generator,
                       knowledge: dict[str, Dimension] | None = None,
                       ) -> dict[str, float]:
    """One true object drawn from the photo prior (benchmark ground truth)."""
    knowledge = knowledge or default_knowledge()
    worlds = sample_worlds(knowledge, 1, rng)
    return {name: float(worlds[name][0]) for name in DIMENSION_NAMES}
