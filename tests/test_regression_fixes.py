import numpy as np
import pytest

from orbisim.physics import compute_accelerations, compute_energy
from orbisim.simulator import run_simulation
from orbisim.state import SimulationState


@pytest.mark.parametrize(
    "bad_masses",
    [
        np.array([1.0, -1.0]),
        np.array([1.0, 0.0]),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
    ],
)
def test_state_rejects_invalid_masses(bad_masses: np.ndarray) -> None:
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.zeros_like(pos)
    with pytest.raises(ValueError):
        SimulationState(bad_masses, pos, vel)


@pytest.mark.parametrize("bad_val", [np.nan, np.inf, -np.inf])
def test_state_rejects_non_finite_kinematics(bad_val: float) -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[bad_val, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.zeros((2, 3))
    with pytest.raises(ValueError):
        SimulationState(masses, pos, vel)

    clean_pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    bad_vel = np.array([[bad_val, 0.0, 0.0], [0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        SimulationState(masses, clean_pos, bad_vel)

    with pytest.raises(ValueError):
        SimulationState(masses, clean_pos, vel, time=bad_val)


def test_unsoftened_overlap_raises_singularity() -> None:
    masses = np.array([1.0, 1.0])
    pos = np.zeros((2, 3))
    vel = np.zeros((2, 3))
    state = SimulationState(masses, pos, vel)

    with pytest.raises(ValueError):
        compute_accelerations(pos, masses, G=1.0, softening=0.0)
    with pytest.raises(ValueError):
        compute_energy(pos, vel, masses, G=1.0, softening=0.0)
    with pytest.raises(ValueError):
        run_simulation(state, dt=0.01, n_steps=1, method="verlet", G=1.0, softening=0.0)

    soft_res = run_simulation(state, dt=0.01, n_steps=1, method="verlet", G=1.0, softening=0.25)
    assert np.all(np.isfinite(soft_res.final_state.positions))


@pytest.mark.parametrize("method", ["euler", "verlet", "rk4"])
def test_simulator_saves_final_state_regardless_of_divisibility(method: str) -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel = np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])
    state = SimulationState(masses, pos, vel)

    res_nondiv = run_simulation(
        state, dt=0.05, n_steps=10, method=method, G=1.0, softening=0.25, save_every=4
    )
    assert res_nondiv.positions.shape[0] == 4  # steps 0, 4, 8, 10
    assert np.isclose(res_nondiv.times[-1], res_nondiv.final_state.time)
    assert np.allclose(res_nondiv.positions[-1], res_nondiv.final_state.positions)

    res_div = run_simulation(
        state, dt=0.05, n_steps=10, method=method, G=1.0, softening=0.25, save_every=5
    )
    assert res_div.positions.shape[0] == 3  # steps 0, 5, 10 (no duplicate)
    assert np.allclose(res_div.positions[-1], res_div.final_state.positions)

    res_large = run_simulation(
        state, dt=0.05, n_steps=10, method=method, G=1.0, softening=0.25, save_every=15
    )
    assert res_large.positions.shape[0] == 2  # steps 0, 10
    assert np.allclose(res_large.positions[-1], res_large.final_state.positions)

    res_zero = run_simulation(
        state, dt=0.05, n_steps=0, method=method, G=1.0, softening=0.25, save_every=4
    )
    assert res_zero.positions.shape[0] == 1  # step 0 only
    assert np.allclose(res_zero.positions[-1], res_zero.final_state.positions)