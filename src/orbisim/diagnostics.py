from dataclasses import dataclass
import numpy as np

from orbisim.simulator import SimulationResult
from orbisim.state import SimulationState


@dataclass
class DiagnosticSummary:
    max_rel_energy_error: float
    final_rel_energy_error: float
    max_momentum_drift: float
    max_angular_momentum_drift: float
    max_com_drift: float
    min_pair_separation: float


def compute_relative_energy_error(energies: np.ndarray) -> np.ndarray:
    """Return |E(t) - E(0)| / |E(0)| along a trajectory."""
    arr = np.asarray(energies, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("energies must be a non-empty 1D array")
    if np.isclose(arr[0], 0.0, atol=1e-15):
        raise ValueError("Initial energy is zero; relative energy error is undefined.")
    return np.abs((arr - arr[0]) / arr[0])


def compute_vector_drift(vectors: np.ndarray) -> np.ndarray:
    """Return Euclidean drift ||v(t) - v(0)|| for shape-(S, 3) vector logs."""
    arr = np.asarray(vectors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("vectors must be a non-empty 2D array")
    return np.linalg.norm(arr - arr[0], axis=1)


def compute_min_pair_separation(positions: np.ndarray) -> float:
    """Return the minimum pairwise distance encountered across all saved frames."""
    arr = np.asarray(positions, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[2] != 3:
        raise ValueError("positions must have shape (S, N, 3) with S >= 1")
    n_bodies = arr.shape[1]
    if n_bodies < 2:
        return float("inf")

    i_idx, j_idx = np.triu_indices(n_bodies, k=1)
    min_sep = float("inf")
    for frame in arr:
        dists = np.linalg.norm(frame[j_idx] - frame[i_idx], axis=1)
        frame_min = float(np.min(dists))
        if frame_min < min_sep:
            min_sep = frame_min
    return min_sep


def compute_state_errors(
    test_state: SimulationState,
    ref_state: SimulationState,
) -> tuple[float, float]:
    """Return Frobenius-norm (position_error, velocity_error) between two states."""
    if test_state.positions.shape != ref_state.positions.shape:
        raise ValueError("test_state and ref_state must have matching body counts")
    pos_err = float(np.linalg.norm(test_state.positions - ref_state.positions))
    vel_err = float(np.linalg.norm(test_state.velocities - ref_state.velocities))
    return pos_err, vel_err


def summarize_result(result: SimulationResult) -> DiagnosticSummary:
    """Compute scalar conservation and close-approach diagnostics for one run.

    Uses result.max_rel_energy_error (evaluated across every integration step)
    when available; otherwise falls back to saved diagnostic frames. Momentum
    drifts, center-of-mass drift, and minimum pair separation are evaluated
    across saved frames.
    """
    rel_dE = compute_relative_energy_error(result.energies)
    p_drift = compute_vector_drift(result.linear_momenta)
    l_drift = compute_vector_drift(result.angular_momenta)
    com_drift = compute_vector_drift(result.center_of_mass)
    min_sep = compute_min_pair_separation(result.positions)

    max_rel_dE = (
        float(np.max(rel_dE))
        if result.max_rel_energy_error is None
        else float(result.max_rel_energy_error)
    )

    return DiagnosticSummary(
        max_rel_energy_error=max_rel_dE,
        final_rel_energy_error=float(rel_dE[-1]),
        max_momentum_drift=float(np.max(p_drift)),
        max_angular_momentum_drift=float(np.max(l_drift)),
        max_com_drift=float(np.max(com_drift)),
        min_pair_separation=min_sep,
    )