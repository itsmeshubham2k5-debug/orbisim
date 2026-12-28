import numpy as np

from orbisim.scenarios import kepler_two_body
from orbisim.simulator import run_simulation


def test_kepler_apoapsis_and_period_rk4() -> None:
    e = 0.6
    a = 1.0
    sc = kepler_two_body(eccentricity=e, semi_major_axis=a, total_mass=1.0, G=1.0)
    mu = sc.G * float(np.sum(sc.state.masses))

    # 2000 steps per period; save initial (0), half-period (1), and full-period (2)
    res = run_simulation(
        sc.state,
        dt=sc.period / 2000,
        n_steps=2000,
        method="rk4",
        G=sc.G,
        save_every=1000,
    )

    # At t = T / 2 (apoapsis): r_a = a(1 + e) = 1.6, v_a = 0.5
    r_apo = res.positions[1, 1] - res.positions[1, 0]
    v_apo = res.velocities[1, 1] - res.velocities[1, 0]
    assert np.isclose(np.linalg.norm(r_apo), a * (1.0 + e), atol=1e-4)
    assert np.isclose(np.linalg.norm(v_apo), 0.5, atol=1e-4)

    # At t = T: relative state returns to periapsis initial condition
    r0_rel = sc.state.positions[1] - sc.state.positions[0]
    v0_rel = sc.state.velocities[1] - sc.state.velocities[0]
    rT_rel = res.positions[2, 1] - res.positions[2, 0]
    vT_rel = res.velocities[2, 1] - res.velocities[2, 0]
    assert np.allclose(rT_rel, r0_rel, atol=1e-4)
    assert np.allclose(vT_rel, v0_rel, atol=1e-4)

    # Eccentricity vector norm stays equal to e = 0.6
    h_vec = np.cross(rT_rel, vT_rel)
    e_vec = np.cross(vT_rel, h_vec) / mu - rT_rel / np.linalg.norm(rT_rel)
    assert np.isclose(np.linalg.norm(e_vec), e, atol=1e-5)

    max_rel_dE = np.max(np.abs((res.energies - res.energies[0]) / res.energies[0]))
    assert max_rel_dE < 1e-5