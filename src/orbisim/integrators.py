from collections.abc import Callable
import numpy as np

from orbisim.state import SimulationState

# Acceleration callback signature: (positions, masses) -> accelerations
AccFn = Callable[[np.ndarray, np.ndarray], np.ndarray]


def euler_step(
    state: SimulationState,
    acc_fn: AccFn,
    dt: float,
) -> SimulationState:
    """Forward Euler step — O(dt) global error, non-symplectic baseline."""
    m = state.masses
    a0 = acc_fn(state.positions, m)
    new_positions = state.positions + state.velocities * dt
    new_velocities = state.velocities + a0 * dt
    return SimulationState(m.copy(), new_positions, new_velocities, state.time + dt)


def velocity_verlet_step(
    state: SimulationState,
    acc_fn: AccFn,
    dt: float,
) -> SimulationState:
    """Velocity Verlet (Kick-Drift-Kick) — O(dt^2), symplectic and time-reversible."""
    m = state.masses
    a0 = acc_fn(state.positions, m)
    v_half = state.velocities + 0.5 * a0 * dt
    new_positions = state.positions + v_half * dt
    a1 = acc_fn(new_positions, m)
    new_velocities = v_half + 0.5 * a1 * dt
    return SimulationState(m.copy(), new_positions, new_velocities, state.time + dt)


def rk4_step(
    state: SimulationState,
    acc_fn: AccFn,
    dt: float,
) -> SimulationState:
    """Classical 4th-order Runge-Kutta — O(dt^4) global error, non-symplectic."""
    r0 = state.positions
    v0 = state.velocities
    m = state.masses

    dr1 = v0
    dv1 = acc_fn(r0, m)

    dr2 = v0 + 0.5 * dt * dv1
    dv2 = acc_fn(r0 + 0.5 * dt * dr1, m)

    dr3 = v0 + 0.5 * dt * dv2
    dv3 = acc_fn(r0 + 0.5 * dt * dr2, m)

    dr4 = v0 + dt * dv3
    dv4 = acc_fn(r0 + dt * dr3, m)

    new_positions = r0 + (dt / 6.0) * (dr1 + 2.0 * dr2 + 2.0 * dr3 + dr4)
    new_velocities = v0 + (dt / 6.0) * (dv1 + 2.0 * dv2 + 2.0 * dv3 + dv4)
    return SimulationState(m.copy(), new_positions, new_velocities, state.time + dt)