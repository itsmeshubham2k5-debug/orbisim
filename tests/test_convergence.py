import numpy as np
import pytest

from orbisim.scenarios import kepler_two_body
from orbisim.simulator import run_simulation


@pytest.mark.parametrize(
    ("method", "step_counts", "min_slope", "max_slope"),
    [
        ("euler", [2000, 4000, 8000, 16000], 0.9, 1.1),
        ("verlet", [400, 800, 1600, 3200], 1.9, 2.1),
        ("rk4", [400, 800, 1600], 3.8, 4.1),
    ],
)
def test_integrator_convergence_order(
    method: str,
    step_counts: list[int],
    min_slope: float,
    max_slope: float,
) -> None:
    sc = kepler_two_body(eccentricity=0.4, semi_major_axis=1.0, total_mass=1.0, G=1.0)
    exact_r_rel = sc.state.positions[1] - sc.state.positions[0]

    dts = []
    errors = []
    for n_steps in step_counts:
        dt = sc.period / n_steps
        res = run_simulation(
            sc.state,
            dt=dt,
            n_steps=n_steps,
            method=method,
            G=sc.G,
            save_every=n_steps,
        )
        r_rel = res.final_state.positions[1] - res.final_state.positions[0]
        dts.append(dt)
        errors.append(np.linalg.norm(r_rel - exact_r_rel))

    slope, _ = np.polyfit(np.log(dts), np.log(errors), deg=1)
    assert min_slope <= slope <= max_slope, f"{method} measured slope={slope:.3f}"