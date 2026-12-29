"""Clip family model: a clip that holds a pipe to a shelf.

Five uncertain dimensions.  The agent designs from its current estimates
(interval midpoints); the printed part then meets the *true* object and the
*true* printer error.  Fit is a set of slack windows: too tight does not go
on, too loose does not hold.
"""
from __future__ import annotations

from dataclasses import dataclass

from .uncertainty import Dimension

DIMENSION_NAMES = [
    "pipe_diameter",
    "shelf_thickness",
    "shelf_lip_height",
    "pipe_shelf_gap",
    "printer_scale_error",
]

# Design offsets (mm added to the estimate) and acceptable slack windows.
# slack = printed_size - true_size; fit requires low <= slack <= high.
CONSTRAINTS = {
    "pipe_diameter": {"offset": 0.5, "slack_low": 0.0, "slack_high": 1.4},
    "shelf_thickness": {"offset": 0.5, "slack_low": 0.0, "slack_high": 1.4},
    "shelf_lip_height": {"offset": 2.0, "slack_low": 0.5, "slack_high": 4.0},
    "pipe_shelf_gap": {"offset": 6.0, "slack_low": 4.0, "slack_high": 9.0},
}
WALL_NOMINAL_MM = 3.0
WALL_MIN_MM = 2.7


def default_knowledge() -> dict[str, Dimension]:
    """Belief from photos alone, before any measurement."""
    return {
        "pipe_diameter": Dimension("pipe_diameter", 28.0, 36.0),
        "shelf_thickness": Dimension("shelf_thickness", 16.0, 24.0),
        "shelf_lip_height": Dimension("shelf_lip_height", 9.0, 13.0),
        "pipe_shelf_gap": Dimension("pipe_shelf_gap", 3.0, 7.0),
        "printer_scale_error": Dimension(
            "printer_scale_error", -0.015, 0.015, unit="fraction",
            measure_cost=2.0, measure_tolerance=0.001,
        ),
    }


@dataclass(frozen=True)
class ClipDesign:
    """Nominal CAD sizes (mm) derived from estimates, printer-compensated."""

    inner_diameter: float
    jaw_opening: float
    hook_depth: float
    arm_length: float
    wall_thickness: float = WALL_NOMINAL_MM

    def as_dict(self) -> dict[str, float]:
        return {
            "inner_diameter_mm": round(self.inner_diameter, 3),
            "jaw_opening_mm": round(self.jaw_opening, 3),
            "hook_depth_mm": round(self.hook_depth, 3),
            "arm_length_mm": round(self.arm_length, 3),
            "wall_thickness_mm": round(self.wall_thickness, 3),
        }


def design_from_estimates(estimates: dict[str, float]) -> ClipDesign:
    """Design rule: estimate + offset, pre-compensated for printer error."""
    comp = 1.0 / (1.0 + estimates["printer_scale_error"])
    return ClipDesign(
        inner_diameter=(estimates["pipe_diameter"]
                        + CONSTRAINTS["pipe_diameter"]["offset"]) * comp,
        jaw_opening=(estimates["shelf_thickness"]
                     + CONSTRAINTS["shelf_thickness"]["offset"]) * comp,
        hook_depth=(estimates["shelf_lip_height"]
                    + CONSTRAINTS["shelf_lip_height"]["offset"]) * comp,
        arm_length=(estimates["pipe_shelf_gap"]
                    + CONSTRAINTS["pipe_shelf_gap"]["offset"]) * comp,
        wall_thickness=WALL_NOMINAL_MM * comp,
    )


def design_from_knowledge(knowledge: dict[str, Dimension]) -> ClipDesign:
    return design_from_estimates(
        {name: dim.midpoint for name, dim in knowledge.items()}
    )


def check_fit(design: ClipDesign, true: dict[str, float]) -> dict[str, bool]:
    """Deterministic fit check of a printed part against the true object."""
    scale = 1.0 + true["printer_scale_error"]
    printed = {
        "pipe_diameter": design.inner_diameter * scale,
        "shelf_thickness": design.jaw_opening * scale,
        "shelf_lip_height": design.hook_depth * scale,
        "pipe_shelf_gap": design.arm_length * scale,
    }
    result = {}
    for name, spec in CONSTRAINTS.items():
        slack = printed[name] - true[name]
        result[name] = spec["slack_low"] <= slack <= spec["slack_high"]
    result["wall_thickness"] = design.wall_thickness * scale >= WALL_MIN_MM
    result["fits"] = all(result.values())
    return result
