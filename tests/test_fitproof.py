"""Tests — pytest-collectable and runnable with plain unittest."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fitproof.clip import (  # noqa: E402
    check_fit,
    default_knowledge,
    design_from_estimates,
    design_from_knowledge,
)
from fitproof.engine import (  # noqa: E402
    estimate_fit,
    next_best_measurement,
    run_agent,
    sample_true_object,
    value_of_information,
)
from fitproof.export import scad_source, write_outputs  # noqa: E402
from fitproof.uncertainty import Dimension, PrinterModel  # noqa: E402


class TestUncertainty(unittest.TestCase):
    def test_dimension_midpoint_width_sigma(self):
        d = Dimension("x", 28.0, 36.0)
        self.assertEqual(d.midpoint, 32.0)
        self.assertEqual(d.width, 8.0)
        self.assertEqual(d.sigma, 2.0)

    def test_dimension_rejects_inverted_range(self):
        with self.assertRaises(ValueError):
            Dimension("x", 10.0, 5.0)

    def test_measurement_collapses_but_keeps_tolerance(self):
        d = Dimension("x", 28.0, 36.0, measure_tolerance=0.05)
        m = d.collapsed(32.1)
        self.assertTrue(m.measured)
        self.assertAlmostEqual(m.low, 32.05)
        self.assertAlmostEqual(m.high, 32.15)
        self.assertFalse(d.measured)  # original untouched

    def test_printer_model_learns_from_test_prints(self):
        printer = PrinterModel()
        before = printer.sigma
        for _ in range(5):
            printer.observe_test_print(40.0, 40.4)  # +1% oversize
        self.assertLess(printer.sigma, before)
        self.assertAlmostEqual(printer.mean, 0.01, delta=0.002)
        dim = printer.as_dimension()
        self.assertTrue(dim.measured)
        self.assertLess(dim.low, printer.mean)
        self.assertGreater(dim.high, printer.mean)

    def test_printer_model_rejects_bad_nominal(self):
        with self.assertRaises(ValueError):
            PrinterModel().observe_test_print(0.0, 1.0)


class TestClipModel(unittest.TestCase):
    def test_design_offsets_and_printer_compensation(self):
        design = design_from_estimates({
            "pipe_diameter": 32.0, "shelf_thickness": 20.0,
            "shelf_lip_height": 11.0, "pipe_shelf_gap": 5.0,
            "printer_scale_error": 0.0,
        })
        self.assertAlmostEqual(design.inner_diameter, 32.5)
        self.assertAlmostEqual(design.jaw_opening, 20.5)
        self.assertAlmostEqual(design.hook_depth, 13.0)
        self.assertAlmostEqual(design.arm_length, 11.0)

    def test_exact_object_fits(self):
        true = {"pipe_diameter": 32.0, "shelf_thickness": 20.0,
                "shelf_lip_height": 11.0, "pipe_shelf_gap": 5.0,
                "printer_scale_error": 0.0}
        self.assertTrue(check_fit(design_from_estimates(true), true)["fits"])

    def test_too_tight_and_too_loose_both_fail(self):
        est = {"pipe_diameter": 32.0, "shelf_thickness": 20.0,
               "shelf_lip_height": 11.0, "pipe_shelf_gap": 5.0,
               "printer_scale_error": 0.0}
        design = design_from_estimates(est)
        big_pipe = dict(est, pipe_diameter=34.0)
        small_pipe = dict(est, pipe_diameter=29.0)
        self.assertFalse(check_fit(design, big_pipe)["pipe_diameter"])
        self.assertFalse(check_fit(design, small_pipe)["pipe_diameter"])


class TestEngine(unittest.TestCase):
    def test_photos_only_probability_is_low(self):
        est = estimate_fit(default_knowledge(), n=8000,
                           rng=np.random.default_rng(1))
        self.assertLess(est.probability, 0.25)
        self.assertGreater(est.probability, 0.0)
        self.assertEqual(set(est.per_constraint),
                         {"pipe_diameter", "shelf_thickness",
                          "shelf_lip_height", "pipe_shelf_gap",
                          "wall_thickness"})

    def test_measuring_everything_raises_probability(self):
        knowledge = default_knowledge()
        truth = {"pipe_diameter": 31.2, "shelf_thickness": 19.4,
                 "shelf_lip_height": 10.6, "pipe_shelf_gap": 4.8,
                 "printer_scale_error": 0.004}
        for name, value in truth.items():
            knowledge[name] = knowledge[name].collapsed(value)
        est = estimate_fit(knowledge, n=8000, rng=np.random.default_rng(2))
        self.assertGreater(est.probability, 0.95)

    def test_voi_picks_a_wide_critical_dimension_first(self):
        current, options = value_of_information(
            default_knowledge(), n=8000, rng=np.random.default_rng(3))
        self.assertEqual(len(options), 5)
        self.assertIn(options[0].name, {"pipe_diameter", "shelf_thickness"})
        self.assertGreater(options[0].expected_gain, 0.0)
        gains = [o.expected_gain for o in options]
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertGreater(options[0].expected_probability_after, current)

    def test_voi_skips_measured_dimensions(self):
        knowledge = default_knowledge()
        knowledge["pipe_diameter"] = knowledge["pipe_diameter"].collapsed(32.0)
        _, options = value_of_information(
            knowledge, n=4000, rng=np.random.default_rng(4))
        self.assertNotIn("pipe_diameter", [o.name for o in options])
        best = next_best_measurement(knowledge, n=4000,
                                     rng=np.random.default_rng(4))
        self.assertIsNotNone(best)

    def test_voi_agent_asks_fewer_than_measure_all(self):
        rng = np.random.default_rng(11)
        voi_counts, all_counts = [], []
        for i in range(30):
            true = sample_true_object(rng)
            voi_counts.append(len(run_agent(
                true, "voi", mc_samples=1500, seed=100 + i).measurements_asked))
            all_counts.append(len(run_agent(
                true, "measure_all", mc_samples=1500,
                seed=100 + i).measurements_asked))
        self.assertLess(float(np.mean(voi_counts)), float(np.mean(all_counts)))
        self.assertTrue(all(c == 5 for c in all_counts))

    def test_photos_only_never_asks(self):
        true = sample_true_object(np.random.default_rng(5))
        run = run_agent(true, "photos_only", mc_samples=1500, seed=5)
        self.assertEqual(run.measurements_asked, [])
        self.assertTrue(run.printed)

    def test_agent_declines_when_confidence_unreachable(self):
        # Impossible threshold + no measurements allowed -> honest decline
        # only if predicted probability is below 0.5.
        true = sample_true_object(np.random.default_rng(6))
        run = run_agent(true, "voi", threshold=0.999, max_measurements=0,
                        mc_samples=2000, seed=6)
        self.assertTrue(run.declined)
        self.assertFalse(run.printed)
        self.assertIsNone(run.actual_fit)

    def test_unknown_strategy_rejected(self):
        true = sample_true_object(np.random.default_rng(7))
        with self.assertRaises(ValueError):
            run_agent(true, "guess", seed=7)

    def test_seeded_runs_are_reproducible(self):
        true = sample_true_object(np.random.default_rng(8))
        a = run_agent(true, "voi", mc_samples=1500, seed=99)
        b = run_agent(true, "voi", mc_samples=1500, seed=99)
        self.assertEqual(a.measurements_asked, b.measurements_asked)
        self.assertAlmostEqual(a.predicted_probability,
                               b.predicted_probability, places=6)


class TestExport(unittest.TestCase):
    def test_scad_contains_design_numbers(self):
        design = design_from_knowledge(default_knowledge())
        src = scad_source(design)
        self.assertIn("inner_diameter = 32.5", src)
        self.assertIn("module pipe_ring()", src)

    def test_write_outputs_creates_files(self):
        design = design_from_knowledge(default_knowledge())
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_outputs(design, {"predicted_fit_probability": 0.9},
                                  tmp)
            self.assertTrue(Path(paths["scad"]).exists())
            payload = json.loads(Path(paths["report"]).read_text())
            self.assertEqual(payload["predicted_fit_probability"], 0.9)
            self.assertIn("inner_diameter_mm", payload["design"])


if __name__ == "__main__":
    unittest.main()
