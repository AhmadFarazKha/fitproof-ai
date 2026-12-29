# FitProof AI — Measure Only What Matters

**An agent that makes a part to fit a real object, and knows which
measurement it is still missing.**

Give it photos of a pipe and a shelf. A routine text-to-CAD agent guesses
the missing dimensions, prints, and the clip does not fit. FitProof treats
every photo dimension as a **range, not a number**, simulates thousands of
possible objects and printer errors, estimates the probability the part
actually fits, and asks for the **one measurement that cuts failure risk
the most** (value of information). It stops when fit probability crosses
your threshold — or declines honestly instead of printing a part it
expects to fail. Test prints update its model of your printer.

By **Ahmad Faraz Khan**, Senior Full-Stack AI Engineer (Islamabad).
Concept sharpened in consultation with Claude, 28 Dec 2026.

## Demo videos & screenshots

- Presentation (98.9s): [`media/presentation.mp4`](media/presentation.mp4)
- Workflow with examples (118.3s): [`media/workflow.mp4`](media/workflow.mp4)

![FitProof AI](docs/screenshot-title.jpg)
![Benchmark results](docs/screenshot-benchmark.jpg)
![Value of information](docs/screenshot-voi.jpg)

## Workflow

```mermaid
flowchart LR
    A["📷 Photos<br/>every dimension = a range"] --> B["🎲 Monte Carlo<br/>6,000 simulated objects<br/>+ printer error"]
    B --> C{"Fit probability<br/>≥ threshold?"}
    C -- "yes" --> F["🖨️ Design + clip.scad<br/>+ fit_report.json"]
    C -- "no" --> D["🎯 Value of information<br/>expected gain per measurement"]
    D --> E["📏 Ask for ONE measurement<br/>the biggest risk-cutter"]
    E --> B
    F --> G["🔁 Test print<br/>updates printer model"]
    G --> B
```

## How it works

1. **Uncertainty ranges** (`fitproof/uncertainty.py`) — each of the five
   uncertain dimensions (pipe diameter, shelf thickness, shelf lip
   height, pipe–shelf gap, printer scale error) is a belief interval.
   A caliper measurement collapses it to value ± instrument tolerance;
   it never pretends to be exact.
2. **Monte Carlo fit simulation** (`fitproof/engine.py`) — thousands of
   possible true objects are drawn from the intervals (normal, σ =
   width/4, truncated). The clip is designed from the midpoints and
   checked against every simulated world using slack windows: too tight
   does not go on, too loose does not hold.
3. **Value of information** — for each unmeasured dimension, every
   simulated world plays "the measurement revealed this value": the
   agent redesigns and re-checks fit in that world. Averaging gives the
   *expected* fit probability after measuring that dimension, before
   knowing what it will say. The agent asks for the largest expected
   gain — not everything, not a guess.
4. **Honest stopping** — at/above threshold it prints; if confidence is
   unreachable it declines rather than wasting filament.
5. **Printer model** — each test coupon updates a Bayesian belief about
   printer scale error, so later designs are pre-compensated.
6. **Real output** (`fitproof/export.py`) — `clip.scad`, a parametric
   OpenSCAD model (render → STL/STEP in your CAD/slicer), plus
   `fit_report.json` with predicted probability and what was measured.

## Measured results (kill test, 1,000 simulated objects)

Criterion fixed before running: VOI must ask **≥25% fewer measurements
than random order** at a fit rate within 2 points of random.
Threshold 95%, seed 42, 2,000 Monte Carlo samples per decision.
Full data: [`results/benchmark.json`](results/benchmark.json).

| Strategy | Fit rate (printed) | 95% CI | Mean measurements |
|---|---|---|---|
| Photos only | 6.1% | 4.8–7.8% | 0.00 |
| Random order | 99.7% | 99.1–99.9% | 4.51 |
| Largest-range heuristic | 99.7% | 99.1–99.9% | 4.00 |
| Measure everything | 100.0% | 99.6–100% | 5.00 |
| **FitProof (VOI)** | **98.2%** | **97.2–98.9%** | **3.01** |

**Kill test: PASSED** — VOI saved **33.3%** of measurements vs random
order. Honest trade-off: it gives up ~1.5 points of fit rate for those
saved measurements, because it stops as soon as confidence crosses the
threshold instead of overshooting. Calibration: when VOI predicted
97.7% mean fit probability, actual fit was 98.2% (990 printed parts in
the 95–100% bin: predicted 97.7%, actual 98.2%).

⚠️ **Scope of these numbers:** simulated objects are drawn from the same
prior the agent believes, so calibration is a simulation-internal claim.
Physical proof needs a printer, calipers, and ≥30 unseen real objects —
that is the next milestone, not a claim made here.

## Run it

```bash
pip install numpy            # only dependency
python3 -m fitproof demo                       # full agent loop, simulated object
python3 -m fitproof ask                        # which measurement is worth taking?
python3 -m fitproof ask --measured pipe_diameter=32.1
python3 -m fitproof design --measured pipe_diameter=32.1 \
    --measured shelf_thickness=19.6 --out out  # writes clip.scad + fit_report.json
python3 scripts/kill_test.py --objects 1000    # benchmark (~45 s)
python3 -m unittest discover -s tests          # 19 tests (pytest-compatible)
```

**Interactive interface:** open `index.html` in any browser — single
file, fully offline, no CDN. Sliders move photo estimates, the gauge
animates live fit probability from a real JavaScript Monte Carlo
mirroring the Python core, the next-best measurement is highlighted,
and the whole page switches between **English | اردو | العربية | 中文**
(one language at a time, RTL for Urdu/Arabic, choice persisted).

## Honest prior art

Text-to-CAD agents with geometry-kernel repair loops exist. Photo +
caliper reconstruction with tolerance coupons is being worked on openly.
Tolerance simulation and value-of-information are established methods.
The candidate novelty here is the **combination inside a CAD agent**:
ranges instead of numbers, fit probability predicted before printing,
the agent itself deciding which single measurement is worth taking, and
a prediction reality can disprove. No claim of being first is made;
the benchmark above is the evidence offered, with its limits stated.

## Project layout

```
fitproof/        Python core: uncertainty, clip model, engine (MC + VOI),
                 export (OpenSCAD + JSON), CLI
index.html       Interactive interface (offline, 4 languages)
scripts/         kill_test.py — 1,000-object benchmark
tests/           19 tests
results/         benchmark.json — measured numbers
```

MIT License. Zero paid APIs; the intelligence is the simulation and the
measurement policy, both running locally.
