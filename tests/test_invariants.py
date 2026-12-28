import numpy as np
import pytest

from orbisim.physics import compute_accelerations, compute_center_of_mass, compute_linear_momentum
from orbisim.simulator import run_simulation
from orbisim.state import SimulationState


def test_newtons_third_law_random_bodies() -> None:
    rng = np.random.default_rng(42)
    masses = rng.uniform(0.5, 5.0, size=5)
    positions = rng.uniform(-2.0, 2.0, size=(5, 3))

    acc = compute_accelerations(positions, masses, G=1.0, softening=0.0)
    net_force = np.sum(masses[:, np.newaxis] * acc, axis=0)

    assert np.linalg.norm(net_force) < 1e-13


def test_conservation_in_barycentric_frame() -> None:
    rng = np.random.default_rng(7)
    masses = rng.uniform(0.5, 3.0, size=5)
    positions = rng.uniform(-2.0, 2.0, size=(5, 3))
    velocities = rng.uniform(-0.5, 0.5, size=(5, 3))

    # Shift to barycentric frame so COM = 0 and P = 0
    positions = positions - compute_center_of_mass(positions, masses)
    v_cm = compute_linear_momentum(velocities, masses) / np.sum(masses)
    velocities = velocities - v_cm

    state = SimulationState(masses, positions, velocities)
    res = run_simulation(state, dt=0.01, n_steps=1000, method="verlet", softening=0.1)

    p_drift = np.max(np.linalg.norm(res.linear_momenta - res.linear_momenta[0], axis=1))
    com_drift = np.max(np.linalg.norm(res.center_of_mass, axis=1))
    l_drift = np.max(np.linalg.norm(res.angular_momenta - res.angular_momenta[0], axis=1))

    assert p_drift < 1e-12
    assert com_drift < 1e-11
    assert l_drift < 1e-11


def test_invalid_state_and_method_raise() -> None:
    with pytest.raises(ValueError):
        SimulationState([1.0, 1.0], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    valid = SimulationState([1.0], [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]])
    with pytest.raises(ValueError):
        run_simulation(valid, dt=0.01, n_steps=10, method="unknown")