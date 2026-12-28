import numpy as np


def compute_accelerations(
    positions: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    softening: float = 0.0,
) -> np.ndarray:
    """Pairwise Newtonian gravitational acceleration, shape (N, 3)."""
    # diff[i, j] = r_j - r_i (vector pointing from body i toward body j)
    diff = positions[np.newaxis, :, :] - positions[:, np.newaxis, :]
    dist_sq = np.sum(diff * diff, axis=2) + softening**2

    # Zero out self-interaction on the diagonal to avoid division by zero
    np.fill_diagonal(dist_sq, 0.0)
    inv_dist3 = np.zeros_like(dist_sq)
    mask = dist_sq > 0.0
    inv_dist3[mask] = dist_sq[mask] ** (-1.5)

    # Multiply by m_j and sum over all j for each body i
    weights = (inv_dist3 * masses[np.newaxis, :])[..., np.newaxis]
    return G * np.sum(diff * weights, axis=1)


def compute_energy(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    G: float = 1.0,
    softening: float = 0.0,
) -> float:
    """Total mechanical energy T + U (upper-triangle pairs avoid double counting)."""
    kinetic = 0.5 * float(np.sum(masses * np.sum(velocities * velocities, axis=1)))
    i_idx, j_idx = np.triu_indices(len(masses), k=1)
    dr = positions[j_idx] - positions[i_idx]
    dist = np.sqrt(np.sum(dr * dr, axis=1) + softening**2)
    potential = -G * float(np.sum(masses[i_idx] * masses[j_idx] / dist))
    return kinetic + potential


def compute_linear_momentum(velocities: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Total linear momentum vector, shape (3,)."""
    return np.sum(masses[:, np.newaxis] * velocities, axis=0)


def compute_angular_momentum(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
) -> np.ndarray:
    """Total angular momentum vector about the origin, shape (3,)."""
    return np.sum(masses[:, np.newaxis] * np.cross(positions, velocities), axis=0)


def compute_center_of_mass(positions: np.ndarray, masses: np.ndarray) -> np.ndarray:
    """Center-of-mass position vector, shape (3,)."""
    return np.sum(masses[:, np.newaxis] * positions, axis=0) / np.sum(masses)