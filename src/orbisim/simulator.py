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
    times: np.ndarray                         # shape (S,)
    positions: np.ndarray                     # shape (S, N, 3)
    velocities: np.ndarray                    # shape (S, N, 3)
    energies: np.ndarray                      # shape (S,)
    linear_momenta: np.ndarray                # shape (S, 3)
    angular_momenta: np.ndarray               # shape (S, 3)
    center_of_mass: np.ndarray                # shape (S, 3)
    final_state: SimulationState
    max_abs_energy_error: float | None = None
    max_rel_energy_error: float | None = None
    max_energy_error_step: int | None = None
    max_energy_error_time: float | None = None
    n_energy_samples: int | None = None


def run_simulation(
    initial_state: SimulationState,
    dt: float,
    n_steps: int,
    method: str = "verlet",
    G: float = 1.0,
    softening: float = 0.0,
    save_every: int = 1,
    track_energy_every_step: bool = True,
) -> SimulationResult:
    """Integrate an N-body system and record conserved diagnostics.

    When track_energy_every_step is True, total energy is evaluated at every
    integration step (steps 0..n_steps) using O(1) extra memory to record exact
    maximum absolute and relative energy errors without storing every trajectory
    position. If initial total energy E0 == 0, max_rel_energy_error is NaN while
    max_abs_energy_error remains well-defined.
    """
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

    initial_energy = compute_energy(state.positions, state.velocities, masses, G, softening)
    abs_e0 = abs(initial_energy)

    max_abs_energy_error: float | None = 0.0 if track_energy_every_step else None
    max_rel_energy_error: float | None = (
        (0.0 if abs_e0 > 0.0 else float("nan")) if track_energy_every_step else None
    )
    max_energy_error_step: int | None = 0 if track_energy_every_step else None
    max_energy_error_time: float | None = t0 if track_energy_every_step else None
    n_energy_samples: int | None = 1 if track_energy_every_step else None

    def update_energy_stats(energy: float, step: int, current_time: float) -> None:
        nonlocal max_abs_energy_error, max_rel_energy_error
        nonlocal max_energy_error_step, max_energy_error_time, n_energy_samples
        assert max_abs_energy_error is not None and n_energy_samples is not None
        abs_err = abs(energy - initial_energy)
        n_energy_samples += 1
        if abs_err > max_abs_energy_error:
            max_abs_energy_error = abs_err
            max_energy_error_step = step
            max_energy_error_time = current_time
            if abs_e0 > 0.0:
                max_rel_energy_error = abs_err / abs_e0

    def record(idx: int, s: SimulationState, energy: float | None = None) -> None:
        times[idx] = s.time
        positions[idx] = s.positions
        velocities[idx] = s.velocities
        energies[idx] = (
            compute_energy(s.positions, s.velocities, masses, G, softening)
            if energy is None
            else energy
        )
        linear_momenta[idx] = compute_linear_momentum(s.velocities, masses)
        angular_momenta[idx] = compute_angular_momentum(s.positions, s.velocities, masses)
        center_of_mass[idx] = compute_center_of_mass(s.positions, masses)

    save_idx = 0
    record(save_idx, state, energy=initial_energy)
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
            is_saved = (step % save_every == 0) or (step == n_steps)
            current_energy = (
                compute_energy(state.positions, state.velocities, masses, G, softening)
                if (track_energy_every_step or is_saved)
                else None
            )
            if track_energy_every_step and current_energy is not None:
                update_energy_stats(current_energy, step, state.time)
            if is_saved:
                record(save_idx, state, energy=current_energy)
                save_idx += 1
    else:
        stepper = euler_step if method == "euler" else rk4_step
        for step in range(1, n_steps + 1):
            state = stepper(state, acc_fn, dt)
            state.time = t0 + step * dt
            is_saved = (step % save_every == 0) or (step == n_steps)
            current_energy = (
                compute_energy(state.positions, state.velocities, masses, G, softening)
                if (track_energy_every_step or is_saved)
                else None
            )
            if track_energy_every_step and current_energy is not None:
                update_energy_stats(current_energy, step, state.time)
            if is_saved:
                record(save_idx, state, energy=current_energy)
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
        max_abs_energy_error=max_abs_energy_error,
        max_rel_energy_error=max_rel_energy_error,
        max_energy_error_step=max_energy_error_step,
        max_energy_error_time=max_energy_error_time,
        n_energy_samples=n_energy_samples,
    )