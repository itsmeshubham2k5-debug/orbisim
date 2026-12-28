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