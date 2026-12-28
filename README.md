# orbisim

![CI](https://github.com/itsmeshubham2k5-debug/orbisim/actions/workflows/ci.yml/badge.svg)

A modular, unit-tested Newtonian N-body orbital simulator in vectorized NumPy comparing **Forward Euler**, **Velocity Verlet** (symplectic Kick–Drift–Kick), and **classical RK4** against exact analytical and periodic benchmarks.

## Governing Equations

In dimensionless code units ($G = 1$, optional Plummer softening $\epsilon$ set to `0.0` for all exact validation benchmarks), the acceleration on body $i$ is:

$$\mathbf{a}_i = G \sum_{\substack{j=1 \\ j \neq i}}^{N} m_j \frac{\mathbf{r}_j - \mathbf{r}_i}{\left(\|\mathbf{r}_j - \mathbf{r}_i\|^2 + \epsilon^2\right)^{3/2}}$$

Total mechanical energy $E$, linear momentum $\mathbf{P}$, and angular momentum $\mathbf{L}$ are logged at every snapshot:

$$E = \frac{1}{2}\sum_{i=1}^{N} m_i \|\mathbf{v}_i\|^2 - G \sum_{i=1}^{N}\sum_{j=i+1}^{N} \frac{m_i m_j}{\sqrt{\|\mathbf{r}_j - \mathbf{r}_i\|^2 + \epsilon^2}}$$

$$\mathbf{P} = \sum_{i=1}^{N} m_i \mathbf{v}_i, \qquad \mathbf{L} = \sum_{i=1}^{N} m_i (\mathbf{r}_i \times \mathbf{v}_i)$$

## Validation Results

### 1. Log–Log Convergence Order (Two-Body Kepler Orbit, $e = 0.4$)

| Integrator | Expected Order | Measured Slope | Notes |
|---|---:|---:|---|
| Forward Euler | 1 | **0.966** | $O(\Delta t)$ global error |
| Velocity Verlet | 2 | **2.000** | Symplectic, time-reversible, 1 force eval/step (cached) |
| Classical RK4 | 4 | **4.087** | Measured in asymptotic window (`400`, `800`, `1600` steps/orbit) |

![Integrator Convergence Study](docs/figures/convergence_study.png)

### 2. Long-Term Energy Drift at Matched Cost (300 Orbits, $e = 0.5$, 400 Force Evals/Orbit)

Velocity Verlet takes 4× finer time steps than RK4 at identical force-evaluation cost (`dt = T/400` vs `dt = T/100`).

| Integrator | Orbit 1 Peak $\|\Delta E / E_0\|$ | Orbit 300 Peak $\|\Delta E / E_0\|$ | Behavior |
|---|---:|---:|---|
| Forward Euler | `2.158e-01` | `1.008e+00` | Unstable; energy grows monotonically past 100% |
| Velocity Verlet | `6.659e-04` | `6.667e-04` | Bounded oscillation; virtually zero secular drift |
| Classical RK4 | `3.356e-05` | `8.874e-03` | ~20× better at Orbit 1, ~13× worse than Verlet by Orbit 300 |

![300-Orbit Energy Drift Study](docs/figures/energy_drift_study.png)

### 3. Chenciner–Montgomery Figure-8 Three-Body Benchmark (3 Periods, Verlet `dt = 0.001`)

| Metric | Measured Value |
|---|---:|
| Final position drift $\|\mathbf{r}(3T) - \mathbf{r}(0)\|$ | `1.484e-05` |
| Max relative energy error $\|\Delta E / E_0\|$ | `5.891e-07` |
| Max angular momentum norm $\|\mathbf{L}(t)\|$ | `1.321e-14` |

![Figure-8 Three-Body Orbit](docs/figures/figure8_demo.png)

## Automated Test Suite (`pytest`)

`tests/` verifies:
* Newton's 3rd law symmetry, linear/angular momentum conservation, and center-of-mass stability in the barycentric frame (`test_invariants.py`)
* Analytical Kepler apoapsis radius/speed, full-period return, and eccentricity vector norm (`test_kepler.py`)
* Automated regression checks asserting convergence slopes match orders 1, 2, and 4 (`test_convergence.py`)
* Velocity Verlet algebraic time-reversibility and Figure-8 periodicity/invariants (`test_figure8.py`)

## Reproduce Locally

```bash
git clone [https://github.com/YOUR_USERNAME/orbisim.git](https://github.com/YOUR_USERNAME/orbisim.git)
cd orbisim
python -m pip install -e ".[dev]"
python -m pytest -v

python experiments/convergence_study.py
python experiments/energy_drift_study.py
python experiments/figure8_demo.py
```

## Current Limitations & Planned v2 Upgrades

* **Scaling:** Direct pairwise force evaluation is $O(N^2)$ in NumPy (fast for small $N$, unsuitable for large $N \gg 10^3$ clusters without Barnes–Hut/FMM or a C++/Numba kernel).
* **Fixed step size:** Uniform $\Delta t$ loses accuracy during unsoftened close encounters; adaptive or regularized stepping is planned.
* **Pure Newtonian point-mass gravity:** Does not yet include orbital perturbations ($J_2$ oblateness, atmospheric drag, SRP) or relativistic corrections.
* **Planned v2:** LEO $J_2$ nodal precession benchmark against analytical theory, ephemeris validation, and a benchmarked C++/Numba force kernel.

---

## Ensemble Validation Study (v2.0)

Beyond single-trajectory benchmarks, `orbisim` evaluates integrator accuracy, tail robustness, and statistical convergence across a reproducible ensemble of **128 virialized 3-body softened clusters** (`G = 1.0`, Plummer softening `0.25`, virial ratio `Q = 0.5`, sphere radius `1.0`, minimum initial separation `0.4`, `T = 2.0`, `seed = 42`), stored portably in `docs/data/cluster_ensemble.npz`.

### Package Extensions & Architecture

* **`initial_conditions.py`** — Barycentric recentering, perturbed ensembles, Kepler eccentricity ensembles, and rejection-sampled virialized N-body clusters.
* **`diagnostics.py`** — Relative energy error, vector drift, minimum pair separation, and Frobenius-norm state comparisons.
* **`reference.py`** — Fine-step reference trajectory generation and self-convergence verification (`base_steps` vs. `2 * base_steps`).
* **`ensembles.py`** — Portable `.npz` persistence (`allow_pickle=False` + JSON metadata), batched ensemble execution, and paired error evaluation.
* **`statistics.py`** — Percentile bootstrap confidence intervals, Welford running mean/SEM, log–log scaling fits, and paired distribution comparisons.

### Reference Verification (Member 0, RK4 1600 vs. 3200 steps)

| Metric | Value | Note |
| :--- | :--- | :--- |
| Final position difference | `6.353e-11` | ~5–6 orders below tested integrator errors |
| Final velocity difference | `4.516e-11` | — |
| Peak `|dE/E0|` (1600 steps) | `3.207e-11` | Reference budget used across sweep |
| Peak `|dE/E0|` (3200 steps) | `2.021e-12` | `15.87x` reduction (theoretical `2^4 = 16x`) |

### Ensemble Accuracy Sweep (`N = 64`, `T = 2.0`)

Measured against a 1600-step RK4 reference; log–log median slopes fitted over `n_steps = [100, 200, 400]`:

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

Over this short `T = 2.0` horizon, RK4 achieves an **8.12x lower median error** than Verlet at matched cost, while exhibiting a heavier right tail (`IQR ≈ 2.6x median`, `p95 / median ≈ 11.4x`) due to its 4x coarser step size on closer 3-body encounters. Velocity Verlet outperforms RK4 on **9.4% (6/64)** of systems.

![Ensemble Reference Comparison](docs/figures/ensemble_reference_comparison.png)

### Statistical Convergence (`N = 128`, Velocity Verlet, 200 steps)

| Statistic (`max |dE/E0|`) | Value |
| :--- | :--- |
| Mean | `1.047e-03` |
| Sample Std | `1.173e-03` |
| 95% Bootstrap CI (2000 resamples) | `[8.621e-04, 1.271e-03]` |
| SEM Scaling Slope (`N >= 10`) | `-0.612` *(theoretical `-0.500`; cumulative single-order sample)* |

![Ensemble Statistical Convergence](docs/figures/ensemble_statistical_convergence.png)

### Reproduce Ensemble Study & Tests

    python -m pytest -v
    python experiments/ensemble_study/generate_ensemble.py
    python experiments/ensemble_study/accuracy_sweep.py
    python experiments/ensemble_study/reference_comparison.py
    python experiments/ensemble_study/statistical_convergence.py