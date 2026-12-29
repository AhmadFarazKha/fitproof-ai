"""Real output files: a parametric OpenSCAD model + a JSON fit report.

OpenSCAD is the manufacturable source: open clip.scad, render, export
STL/STEP in your slicer/CAD.  FitProof does not claim to slice or print.
"""
from __future__ import annotations

import json
from pathlib import Path

from .clip import ClipDesign


def scad_source(design: ClipDesign) -> str:
    d = design.as_dict()
    return f"""// FitProof AI - pipe-to-shelf clip (parametric, units: mm)
// Generated from measured/estimated dimensions; see fit_report.json
// for the predicted fit probability and what was actually measured.
inner_diameter = {d['inner_diameter_mm']};
jaw_opening    = {d['jaw_opening_mm']};
hook_depth     = {d['hook_depth_mm']};
arm_length     = {d['arm_length_mm']};
wall           = {d['wall_thickness_mm']};
clip_width     = 18;

module pipe_ring() {{
    difference() {{
        cylinder(h = clip_width, d = inner_diameter + 2 * wall, $fn = 96);
        translate([0, 0, -1])
            cylinder(h = clip_width + 2, d = inner_diameter, $fn = 96);
        // opening so the ring can snap over the pipe
        translate([0, -inner_diameter / 2, -1])
            cube([inner_diameter, inner_diameter / 2, clip_width + 2]);
    }}
}}

module shelf_jaw() {{
    // arm from ring to shelf edge, jaw over the shelf, hook behind the lip
    translate([inner_diameter / 2, 0, 0]) {{
        cube([arm_length, wall, clip_width]);                       // arm
        translate([arm_length, 0, 0])
            cube([wall, jaw_opening + wall, clip_width]);           // drop
        translate([arm_length - hook_depth, jaw_opening, 0])
            cube([hook_depth + wall, wall, clip_width]);            // hook
    }}
}}

pipe_ring();
shelf_jaw();
"""


def write_outputs(design: ClipDesign, report: dict,
                  out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scad_path = out / "clip.scad"
    report_path = out / "fit_report.json"
    scad_path.write_text(scad_source(design), encoding="utf-8")
    payload = {"design": design.as_dict(), **report}
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"scad": str(scad_path), "report": str(report_path)}
