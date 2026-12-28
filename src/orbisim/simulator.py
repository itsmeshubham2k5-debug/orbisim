from dataclasses import dataclass
from functools import partial
import numpy as np

from orbisim.integrators import euler_step, rk4_step
from orbisim.physics import (
    compute_accelerations,
    compute_angular_momentum,
    compute_center_of_mass,
    compute_energy,
    compute_linear_momentum,
)
from orbisim.state import SimulationState


@dataclass
class SimulationResult:
    times: np.ndarray            # shape (S,)
    positions: np.ndarray        # shape (S, N, 3)
    velocities: np.ndarray       # shape (S, N, 3)
    energies: np.ndarray         # shape (S,)
    linear_momenta: np.ndarray   # shape (S, 3)
    angular_momenta: np.ndarray  # shape (S, 3)
    center_of_mass: np.ndarray   # shape (S, 3)
    final_state: SimulationState


def run_simulation(
    initial_state: SimulationState,
    dt: float,
    n_steps: int,
    method: str = "verlet",
    G: float = 1.0,
    softening: float = 0.0,
    save_every: int = 1,
) -> SimulationResult:
    """Integrate an N-body system for n_steps and record conserved diagnostics."""
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative")
    if save_every < 1:
        raise ValueError("save_every must be >= 1")
    if method not in {"euler", "verlet", "rk4"}:
        raise ValueError(f"Unknown method '{method}'. Use 'euler', 'verlet', or 'rk4'.")

    acc_fn = partial(compute_accelerations, G=G, softening=softening)
    masses = initial_state.masses.copy()
    t0 = initial_state.time
    state = SimulationState(
        masses,
        initial_state.positions.copy(),
        initial_state.velocities.copy(),
        t0,
    )

    n_saved = (n_steps // save_every) + 1 + int(n_steps % save_every != 0)
    n_bodies = len(masses)

    times = np.empty(n_saved, dtype=np.float64)
    positions = np.empty((n_saved, n_bodies, 3), dtype=np.float64)
    velocities = np.empty((n_saved, n_bodies, 3), dtype=np.float64)
    energies = np.empty(n_saved, dtype=np.float64)
    linear_momenta = np.empty((n_saved, 3), dtype=np.float64)
    angular_momenta = np.empty((n_saved, 3), dtype=np.float64)
    center_of_mass = np.empty((n_saved, 3), dtype=np.float64)

    def record(idx: int, s: SimulationState) -> None:
        times[idx] = s.time
        positions[idx] = s.positions
        velocities[idx] = s.velocities
        energies[idx] = compute_energy(s.positions, s.velocities, masses, G, softening)
        linear_momenta[idx] = compute_linear_momentum(s.velocities, masses)
        angular_momenta[idx] = compute_angular_momentum(s.positions, s.velocities, masses)
        center_of_mass[idx] = compute_center_of_mass(s.positions, masses)

    save_idx = 0
    record(save_idx, state)
    save_idx += 1

    # Velocity Verlet caches acceleration between steps (1 force eval per step)
    if method == "verlet":
        acc = acc_fn(state.positions, masses)
        for step in range(1, n_steps + 1):
            v_half = state.velocities + 0.5 * acc * dt
            new_pos = state.positions + v_half * dt
            new_acc = acc_fn(new_pos, masses)
            new_vel = v_half + 0.5 * new_acc * dt
            state = SimulationState(masses, new_pos, new_vel, t0 + step * dt)
            acc = new_acc
            if step % save_every == 0 or step == n_steps:
                record(save_idx, state)
                save_idx += 1
    else:
        stepper = euler_step if method == "euler" else rk4_step
        for step in range(1, n_steps + 1):
            state = stepper(state, acc_fn, dt)
            state.time = t0 + step * dt
            if step % save_every == 0 or step == n_steps:
                record(save_idx, state)
                save_idx += 1

    final_state = SimulationState(
        masses.copy(), state.positions.copy(), state.velocities.copy(), state.time
    )
    return SimulationResult(
        times=times,
        positions=positions,
        velocities=velocities,
        energies=energies,
        linear_momenta=linear_momenta,
        angular_momenta=angular_momenta,
        center_of_mass=center_of_mass,
        final_state=final_state,
    )