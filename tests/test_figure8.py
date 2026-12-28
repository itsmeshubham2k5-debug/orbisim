import numpy as np

from orbisim.scenarios import figure_eight_three_body
from orbisim.simulator import run_simulation
from orbisim.state import SimulationState


def test_verlet_time_reversibility() -> None:
    sc = figure_eight_three_body()
    dt = 0.005
    n_steps = 500

    fwd = run_simulation(sc.state, dt=dt, n_steps=n_steps, method="verlet", G=sc.G, save_every=n_steps)
    reversed_start = SimulationState(
        sc.state.masses,
        fwd.final_state.positions,
        -fwd.final_state.velocities,
        time=0.0,
    )
    bwd = run_simulation(reversed_start, dt=dt, n_steps=n_steps, method="verlet", G=sc.G, save_every=n_steps)

    recovered_pos = bwd.final_state.positions
    recovered_vel = -bwd.final_state.velocities

    assert np.allclose(recovered_pos, sc.state.positions, atol=1e-10)
    assert np.allclose(recovered_vel, sc.state.velocities, atol=1e-10)


def test_figure8_periodicity_and_invariants() -> None:
    sc = figure_eight_three_body()
    n_steps = 6326  # dt ~ 0.001
    dt = sc.period / n_steps

    res = run_simulation(sc.state, dt=dt, n_steps=n_steps, method="verlet", G=sc.G, save_every=20)

    pos_error = np.linalg.norm(res.final_state.positions - sc.state.positions)
    max_rel_dE = np.max(np.abs((res.energies - res.energies[0]) / res.energies[0]))
    max_p = np.max(np.linalg.norm(res.linear_momenta, axis=1))
    max_l = np.max(np.linalg.norm(res.angular_momenta, axis=1))

    assert pos_error < 1e-3
    assert max_rel_dE < 1e-5
    assert max_p < 1e-12
    assert max_l < 1e-12