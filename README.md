# orbisim

**A Newtonian gravitational N-body simulation and numerical validation framework** written in vectorized Python (NumPy, SciPy/Matplotlib) with automated unit testing and GitHub Actions CI.

> **Current Scope & Limitations:** `orbisim` currently validates integrator order, invariant conservation, singularity/input handling, and short-horizon numerical error across a softened 3-body ensemble. **It is not yet advertised or validated as a framework for chaotic ensemble reliability**—that capability has not been demonstrated and is defined strictly as planned future research below.

---

## Core Design & Software Hardening

* **Core modules (`src/orbisim/`):** `state.py`, `physics.py`, `integrators.py` (Forward Euler, Velocity Verlet, RK4), `simulator.py`, and `scenarios.py`.
* **Ensemble & validation modules (`src/orbisim/`):**
  * `initial_conditions.py` — Barycentric recentering, perturbed ensembles, Kepler eccentricity ensembles, and rejection-sampled virialized N-body clusters.
  * `diagnostics.py` — Relative energy error, vector drift, minimum pair separation, and Frobenius-norm state comparisons.
  * `reference.py` — Fine-step reference trajectory generation and self-convergence verification (`base_steps` vs. `2 * base_steps`).
  * `ensembles.py` — Portable `.npz` persistence (`allow_pickle=False` + JSON metadata), batched ensemble execution, and paired error evaluation.
  * `statistics.py` — Percentile bootstrap confidence intervals, Welford running mean/SEM, log–log scaling fits, and paired distribution comparisons.
* **Numerical robustness & test suite (`tests/`):** **24 automated `pytest` tests** across 6 test modules (`test_convergence.py`, `test_ensemble.py`, `test_figure8.py`, `test_invariants.py`, `test_kepler.py`, `test_regression_fixes.py`), covering:
  * Strict rejection of non-positive or non-finite masses, non-finite positions/velocities/time, and negative softening.
  * Explicit `ValueError` on exact unsoftened particle overlap instead of silent zero acceleration or singular potential energy.
  * Guaranteed recording of the final simulation state in saved diagnostics even when `n_steps` is not divisible by `save_every` (including `save_every > n_steps` and `n_steps = 0`).

---

## Software Validation Benchmarks

Two-body Keplerian motion and the periodic three-body Figure-8 orbit are retained as **software validation benchmarks** to verify physical invariants, time-reversibility, and expected numerical convergence orders of the integrators:

* `experiments/convergence_study.py` — Step-size convergence check against reference trajectories.
* `experiments/energy_drift_study.py` — Long-term energy drift comparison across Forward Euler, Velocity Verlet, and RK4.
* `experiments/figure8_demo.py` — Three-body Figure-8 periodicity and invariant conservation benchmark.

*(Run the scripts under `experiments/` to reproduce the benchmark diagnostics and figures.)*

---

## Numerical-Error Ensemble Study (Completed Baseline, v2.0)

Beyond single-trajectory software benchmarks, `orbisim` currently measures **numerical integration error** across a reproducible ensemble of **128 virialized 3-body softened clusters** (`G = 1.0`, Plummer softening `0.25`, virial ratio `Q = 0.5`, sphere radius `1.0`, minimum initial separation `0.4`, `T = 2.0`, `seed = 42`), stored in `docs/data/cluster_ensemble.npz`.

### Numerical-Error Convergence vs. Physical-Outcome Convergence

It is important to distinguish what this baseline **does** and **does not** establish:

* **Numerical-error convergence (measured here):** Measures how truncation error (`||r(T) - r_ref(T)||`), peak relative energy error (`max |dE/E0|`), reference self-convergence, and the sampling uncertainty (bootstrap CI and SEM) of **energy errors** behave with step size and ensemble size over a short `T = 2.0` softened horizon.
* **Physical-outcome convergence (not yet measured):** Does **not** classify systems into regular vs. chaotic regimes, track long-horizon sensitive dependence, evaluate binary binding-energy or escaper-velocity accuracy, or establish whether small conservation errors guarantee reliable physical outcome distributions.

### Reference Self-Convergence (Member 0, RK4 1600 vs. 3200 steps)

| Metric | Value | Note |
| :--- | :--- | :--- |
| Final position difference | `6.353e-11` | ~5–6 orders below tested integrator errors |
| Final velocity difference | `4.516e-11` | — |
| Peak `|dE/E0|` (1600 steps) | `3.207e-11` | Reference budget used across sweep |
| Peak `|dE/E0|` (3200 steps) | `2.021e-12` | `15.87x` reduction (theoretical `2^4 = 16x`) |

### Ensemble Accuracy Sweep (`N = 64`, `T = 2.0`)

Measured against the 1600-step RK4 reference; log–log median slopes fitted over `n_steps = [100, 200, 400]`:

| Integrator | Median Position-Error Slope | Expected |
| :--- | :--- | :--- |
| Forward Euler | `0.920` | `1` |
| Velocity Verlet | `2.001` | `2` |
| RK4 | `4.464` | `4` *(slightly pre-asymptotic at `n_steps = 100`)* |

![Ensemble Accuracy Sweep](docs/figures/ensemble_accuracy_sweep.png)

### Matched-Cost Reference Comparison (400 Force Evals/System, `N = 64`, `T = 2.0`)

| Integrator | Steps | Median Pos Error | IQR | p95 |
| :--- | ---: | :--- | :--- | :--- |
| Forward Euler | 400 | `1.251e-01` | `1.564e-01` | `4.354e-01` |
| Velocity Verlet | 400 | `5.466e-05` | `5.068e-05` | `1.741e-04` |
| RK4 | 100 | `6.730e-06` | `1.733e-05` | `7.640e-05` |

Over this short `T = 2.0` horizon, RK4 achieves an **8.12x lower median error** than Velocity Verlet at matched force-evaluation cost, while showing a heavier right tail (`IQR ≈ 2.6x median`, `p95 / median ≈ 11.4x`) due to its 4x coarser step size on closer 3-body encounters. Velocity Verlet outperforms RK4 on **9.4% (6/64)** of systems.

![Ensemble Reference Comparison](docs/figures/ensemble_reference_comparison.png)

### Sampling Convergence of Numerical Energy Errors (`N = 128`, Velocity Verlet, 200 steps)

The result below describes the **statistical convergence of numerical energy errors** (`max |dE/E0|`) across the ensemble—not the convergence of physical three-body outcomes.

| Statistic (`max |dE/E0|`) | Value |
| :--- | :--- |
| Mean | `1.047e-03` |
| Sample Std | `1.173e-03` |
| 95% Bootstrap CI (2000 resamples) | `[8.621e-04, 1.271e-03]` |
| SEM Scaling Slope (`N >= 10`) | `-0.612` *(theoretical `-0.500`; cumulative single-order sample)* |

![Ensemble Statistical Convergence](docs/figures/ensemble_statistical_convergence.png)

---

## Planned Research Direction: Three-Body Ensemble Reliability *(Not Yet Executed)*

To expand `orbisim` from numerical-error benchmarking toward research-specific ensemble reliability experiments, the planned study compares approximate numerical integrations against high-accuracy reference calculations across two dynamically distinct categories of three-body systems:

### System Categories

**Category A: Regular configurations**
Systems demonstrating regular or periodic dynamical behaviour under a defined classification procedure.

**Category B: Chaotic configurations**
Systems demonstrating chaotic behaviour under an established diagnostic.

For each category, simulations will be run across different numerical integration settings, energy and angular momentum errors will be recorded, and final physical outcomes will be compared against high-accuracy reference calculations.

### Planned Experimental Structure

| Experiment | What we investigate |
| :---: | :--- |
| 1 | Numerical conservation in regular systems |
| 2 | Numerical conservation in chaotic systems |
| 3 | Accuracy of binary binding-energy predictions |
| 4 | Accuracy of escaper-velocity predictions |
| 5 | Agreement between approximate and reference distributions |
| 6 | Relationship between conservation errors and outcome reliability |
| 7 | Dependence of statistical uncertainty on ensemble size |

---

## Repository Structure

    orbisim/
    ├── src/orbisim/
    │   ├── state.py
    │   ├── physics.py
    │   ├── integrators.py
    │   ├── simulator.py
    │   ├── scenarios.py
    │   ├── initial_conditions.py
    │   ├── diagnostics.py
    │   ├── reference.py
    │   ├── ensembles.py
    │   └── statistics.py
    ├── experiments/
    │   ├── convergence_study.py
    │   ├── energy_drift_study.py
    │   ├── figure8_demo.py
    │   └── ensemble_study/
    │       ├── generate_ensemble.py
    │       ├── accuracy_sweep.py
    │       ├── reference_comparison.py
    │       └── statistical_convergence.py
    ├── tests/
    │   ├── test_convergence.py
    │   ├── test_ensemble.py
    │   ├── test_figure8.py
    │   ├── test_invariants.py
    │   ├── test_kepler.py
    │   └── test_regression_fixes.py
    └── docs/
        ├── data/cluster_ensemble.npz
        └── figures/

---

## Installation & Reproduction

    pip install -e .
    python -m pytest -v

### Software Validation Benchmarks

    python experiments/convergence_study.py
    python experiments/energy_drift_study.py
    python experiments/figure8_demo.py

### Numerical-Error Ensemble Study (v2.0 Baseline)

    python experiments/ensemble_study/generate_ensemble.py
    python experiments/ensemble_study/accuracy_sweep.py
    python experiments/ensemble_study/reference_comparison.py
    python experiments/ensemble_study/statistical_convergence.py

---

## Separate Future Development *(Unrelated to Three-Body Research)*

The items below are tracked independently from the current three-body numerical reliability study:

* **LEO $J_2$ oblateness precession module:** Non-spherical Earth perturbation model and analytical nodal-precession check for spacecraft-orbit applications.