import numpy as np
import pytest

from orbisim.simulator import run_simulation
from orbisim.state import SimulationState


@pytest.mark.parametrize("method", ["euler", "verlet", "rk4"])
def test_sparse_save_matches_full_step_energy_extrema(method: str) -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.zeros((2, 3))
    state = SimulationState(masses, pos, vel)

    res_sparse = run_simulation(
        state, dt=0.05, n_steps=40, method=method, G=1.0, softening=0.2, save_every=40
    )
    res_full = run_simulation(
        state, dt=0.05, n_steps=40, method=method, G=1.0, softening=0.2, save_every=1
    )

    full_abs_errors = np.abs(res_full.energies - res_full.energies[0])
    expected_step = int(np.argmax(full_abs_errors))
    expected_abs = float(full_abs_errors[expected_step])
    expected_rel = expected_abs / abs(float(res_full.energies[0]))

    assert res_sparse.positions.shape[0] == 2  # only steps 0 and 40 stored
    assert res_sparse.n_energy_samples == 41   # every step 0..40 evaluated
    assert res_sparse.max_energy_error_step == expected_step
    assert np.isclose(res_sparse.max_energy_error_time, expected_step * 0.05)
    assert np.isclose(res_sparse.max_abs_energy_error, expected_abs, rtol=1e-15, atol=0.0)
    assert np.isclose(res_sparse.max_rel_energy_error, expected_rel, rtol=1e-15, atol=0.0)



def test_verlet_catches_unsaved_mid_step_energy_peak() -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    vel = np.zeros((2, 3))
    state = SimulationState(masses, pos, vel)

    res = run_simulation(
        state, dt=0.05, n_steps=100, method="verlet", G=1.0, softening=0.4, save_every=100
    )
    saved_only_rel = float(np.max(np.abs(res.energies - res.energies[0])) / abs(res.energies[0]))

    assert res.positions.shape[0] == 2
    assert 0 < res.max_energy_error_step < 100
    assert res.max_rel_energy_error > saved_only_rel

def test_track_energy_every_step_false_disables_per_step_stats() -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel = np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])
    state = SimulationState(masses, pos, vel)

    res = run_simulation(
        state,
        dt=0.05,
        n_steps=10,
        method="verlet",
        G=1.0,
        softening=0.25,
        save_every=5,
        track_energy_every_step=False,
    )
    assert res.energies.shape[0] == 3
    assert res.max_abs_energy_error is None
    assert res.max_rel_energy_error is None
    assert res.max_energy_error_step is None
    assert res.max_energy_error_time is None
    assert res.n_energy_samples is None


def test_zero_initial_energy_reports_nan_relative_and_finite_absolute() -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel = np.array([[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]])  # U = -1.0, T = +1.0 => E0 = 0.0
    state = SimulationState(masses, pos, vel)

    res = run_simulation(
        state, dt=0.1, n_steps=5, method="euler", G=1.0, softening=0.0, save_every=5
    )
    assert res.n_energy_samples == 6
    assert np.isnan(res.max_rel_energy_error)
    assert res.max_abs_energy_error is not None and res.max_abs_energy_error > 0.0


def test_zero_steps_records_single_energy_sample() -> None:
    masses = np.array([1.0, 1.0])
    pos = np.array([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0]])
    vel = np.array([[0.0, -0.5, 0.0], [0.0, 0.5, 0.0]])
    state = SimulationState(masses, pos, vel)

    res = run_simulation(
        state, dt=0.05, n_steps=0, method="verlet", G=1.0, softening=0.25, save_every=4
    )
    assert res.positions.shape[0] == 1
    assert res.n_energy_samples == 1
    assert res.max_abs_energy_error == 0.0
    assert res.max_rel_energy_error == 0.0
    assert res.max_energy_error_step == 0