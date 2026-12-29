"""Uncertainty ranges: a photo dimension is a range, never a single number."""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Dimension:
    """One uncertain dimension of the real object (or of the printer).

    ``low``/``high`` are the agent's current belief interval.  A caliper
    measurement collapses the interval to ``value +/- tolerance``; it never
    pretends the value is known exactly.
    """

    name: str
    low: float
    high: float
    unit: str = "mm"
    measured: bool = False
    measure_cost: float = 1.0  # relative effort: caliper = 1, test coupon = 2
    measure_tolerance: float = 0.05

    def __post_init__(self) -> None:
        if self.high < self.low:
            raise ValueError(f"{self.name}: high < low")
        if self.measure_tolerance < 0:
            raise ValueError(f"{self.name}: negative tolerance")

    @property
    def midpoint(self) -> float:
        return (self.low + self.high) / 2.0

    @property
    def width(self) -> float:
        return self.high - self.low

    @property
    def sigma(self) -> float:
        """Photo-estimate spread: the interval is treated as roughly +/-2 sigma."""
        return max(self.width / 4.0, 1e-9)

    def collapsed(self, value: float) -> "Dimension":
        """Return the belief after measuring ``value`` with this instrument."""
        tol = self.measure_tolerance
        return replace(
            self, low=value - tol, high=value + tol, measured=True
        )

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


class PrinterModel:
    """Belief about the printer's scale error, updated by test prints.

    Each test print measures a printed coupon against its nominal size,
    giving one observation of the scale error.  Observations shrink the
    belief interval (normal-normal update); the model never claims the
    printer is exact.
    """

    def __init__(self, low: float = -0.015, high: float = 0.015) -> None:
        self._mean = (low + high) / 2.0
        self._sigma = max((high - low) / 4.0, 1e-9)
        self.observations: list[float] = []

    @property
    def mean(self) -> float:
        return self._mean

    @property
    def sigma(self) -> float:
        return self._sigma

    def as_dimension(self, name: str = "printer_scale_error") -> Dimension:
        return Dimension(
            name=name,
            low=self._mean - 2 * self._sigma,
            high=self._mean + 2 * self._sigma,
            unit="fraction",
            measured=bool(self.observations),
            measure_cost=2.0,
            measure_tolerance=0.001,
        )

    def observe_test_print(self, nominal_mm: float, measured_mm: float,
                           observation_sigma: float = 0.002) -> float:
        """Record one coupon: returns the observed scale error."""
        if nominal_mm <= 0:
            raise ValueError("nominal_mm must be positive")
        observed = measured_mm / nominal_mm - 1.0
        # Normal-normal conjugate update.
        prior_var = self._sigma ** 2
        obs_var = observation_sigma ** 2
        post_var = 1.0 / (1.0 / prior_var + 1.0 / obs_var)
        self._mean = post_var * (self._mean / prior_var + observed / obs_var)
        self._sigma = post_var ** 0.5
        self.observations.append(observed)
        return observed
