import numpy as np

from orbisim.physics import (
    compute_center_of_mass,
    compute_energy,
    compute_linear_momentum,
)
from orbisim.scenarios import kepler_two_body
from orbisim.state import SimulationState


def to_barycentric_frame(
    masses: np.ndarray,
    positions: np.ndarray,
    velocities: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Shift positions and velocities so COM = 0 and total linear momentum P = 0."""
    m = np.asarray(masses, dtype=np.float64)
    pos = np.array(positions, dtype=np.float64, copy=True)
    vel = np.array(velocities, dtype=np.float64, copy=True)

    total_mass = float(np.sum(m))
    if total_mass <= 0.0:
        raise ValueError("total mass must be positive")

    pos -= compute_center_of_mass(pos, m)
    vel -= compute_linear_momentum(vel, m) / total_mass
    return pos, vel


def sample_perturbed_ensemble(
    base_state: SimulationState,
    n_members: int,
    pos_std: float = 1e-3,
    vel_std: float = 1e-3,
    seed: int = 42,
    recenter: bool = True,
) -> list[SimulationState]:
    """Generate Gaussian perturbations around any base SimulationState."""
    if n_members < 1:
        raise ValueError("n_members must be >= 1")
    if pos_std < 0.0 or vel_std < 0.0:
        raise ValueError("pos_std and vel_std must be non-negative")

    rng = np.random.default_rng(seed)
    states: list[SimulationState] = []

    for _ in range(n_members):
        masses = base_state.masses.copy()
        pos = base_state.positions + rng.normal(0.0, pos_std, size=base_state.positions.shape)
        vel = base_state.velocities + rng.normal(0.0, vel_std, size=base_state.velocities.shape)
        if recenter:
            pos, vel = to_barycentric_frame(masses, pos, vel)
        states.append(SimulationState(masses, pos, vel, time=base_state.time))

    return states


def sample_kepler_eccentricity_ensemble(
    n_members: int,
    e_min: float = 0.15,
    e_max: float = 0.55,
    semi_major_axis: float = 1.0,
    total_mass: float = 1.0,
    mass_ratio: float = 1.0,
    G: float = 1.0,
    seed: int = 42,
) -> list[SimulationState]:
    """Sample bound two-body Kepler orbits sharing the same semi-major axis and period."""
    if n_members < 1:
        raise ValueError("n_members must be >= 1")
    if not (0.0 <= e_min <= e_max < 1.0):
        raise ValueError("Require 0 <= e_min <= e_max < 1")

    rng = np.random.default_rng(seed)
    eccentricities = rng.uniform(e_min, e_max, size=n_members)
    return [
        kepler_two_body(
            eccentricity=float(e),
            semi_major_axis=semi_major_axis,
            total_mass=total_mass,
            mass_ratio=mass_ratio,
            G=G,
        ).state
        for e in eccentricities
    ]


def _sample_separated_ball_positions(
    rng: np.random.Generator,
    n_bodies: int,
    radius: float,
    min_separation: float,
    max_attempts: int = 20_000,
) -> np.ndarray:
    """Rejection-sample positions inside a sphere with minimum pairwise spacing."""
    points: list[np.ndarray] = []
    attempts = 0
    while len(points) < n_bodies:
        if attempts >= max_attempts:
            raise RuntimeError(
                "Could not place bodies with the requested min_initial_separation inside radius."
            )
        attempts += 1
        candidate = rng.uniform(-radius, radius, size=3)
        if np.linalg.norm(candidate) > radius:
            continue
        if all(np.linalg.norm(candidate - p) >= min_separation for p in points):
            points.append(candidate)
    return np.vstack(points)


def sample_virialized_cluster_ensemble(
    n_members: int,
    n_bodies: int = 3,
    virial_ratio: float = 0.5,
    radius: float = 1.0,
    softening: float = 0.25,
    G: float = 1.0,
    min_initial_separation: float = 0.4,
    masses: np.ndarray | None = None,
    seed: int = 42,
) -> list[SimulationState]:
    """Sample softened N-body clusters scaled to target virial ratio Q = K / |U|."""
    if n_members < 1:
        raise ValueError("n_members must be >= 1")
    if n_bodies < 2:
        raise ValueError("n_bodies must be >= 2")
    if virial_ratio <= 0.0 or radius <= 0.0 or G <= 0.0:
        raise ValueError("virial_ratio, radius, and G must be positive")
    if softening < 0.0 or min_initial_separation < 0.0:
        raise ValueError("softening and min_initial_separation must be non-negative")

    if masses is None:
        base_masses = np.ones(n_bodies, dtype=np.float64)
    else:
        base_masses = np.asarray(masses, dtype=np.float64)
        if base_masses.shape != (n_bodies,) or np.any(base_masses <= 0.0):
            raise ValueError("masses must be a positive 1D array of length n_bodies")

    rng = np.random.default_rng(seed)
    states: list[SimulationState] = []

    for _ in range(n_members):
        m = base_masses.copy()
        pos = _sample_separated_ball_positions(
            rng, n_bodies=n_bodies, radius=radius, min_separation=min_initial_separation
        )
        vel = rng.normal(0.0, 1.0, size=(n_bodies, 3))
        pos, vel = to_barycentric_frame(m, pos, vel)

        kinetic = 0.5 * float(np.sum(m * np.sum(vel**2, axis=1)))
        total_energy = compute_energy(pos, vel, m, G=G, softening=softening)
        potential = total_energy - kinetic
        if kinetic <= 0.0 or potential >= 0.0:
            raise ValueError("Invalid cluster energies encountered during virial scaling")

        scale = float(np.sqrt(virial_ratio * abs(potential) / kinetic))
        vel *= scale
        states.append(SimulationState(m, pos, vel, time=0.0))

    return states
