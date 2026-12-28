from dataclasses import dataclass
import numpy as np

from orbisim.state import SimulationState


@dataclass
class Scenario:
    name: str
    state: SimulationState
    G: float
    period: float
    softening: float = 0.0


def kepler_two_body(
    eccentricity: float = 0.6,
    semi_major_axis: float = 1.0,
    total_mass: float = 1.0,
    mass_ratio: float = 1.0,
    G: float = 1.0,
) -> Scenario:
    """Two-body Kepler orbit starting at periapsis in the barycentric frame."""
    if not (0.0 <= eccentricity < 1.0):
        raise ValueError("eccentricity must satisfy 0 <= e < 1 for a bound orbit")

    m1 = total_mass / (1.0 + mass_ratio)
    m2 = total_mass * mass_ratio / (1.0 + mass_ratio)
    mu = G * total_mass

    # Periapsis separation and speed from the vis-viva equation
    r_p = semi_major_axis * (1.0 - eccentricity)
    v_p = float(np.sqrt((mu / semi_major_axis) * (1.0 + eccentricity) / (1.0 - eccentricity)))
    period = float(2.0 * np.pi * np.sqrt(semi_major_axis**3 / mu))

    r_rel = np.array([r_p, 0.0, 0.0], dtype=np.float64)
    v_rel = np.array([0.0, v_p, 0.0], dtype=np.float64)

    positions = np.vstack([-(m2 / total_mass) * r_rel, (m1 / total_mass) * r_rel])
    velocities = np.vstack([-(m2 / total_mass) * v_rel, (m1 / total_mass) * v_rel])
    masses = np.array([m1, m2], dtype=np.float64)

    return Scenario(
        name=f"kepler_e{eccentricity}",
        state=SimulationState(masses, positions, velocities, time=0.0),
        G=G,
        period=period,
    )


def figure_eight_three_body() -> Scenario:
    """Chenciner-Montgomery equal-mass Figure-8 periodic three-body orbit (G=1)."""
    masses = np.ones(3, dtype=np.float64)
    positions = np.array(
        [
            [-0.97000436, 0.24308753, 0.0],
            [0.97000436, -0.24308753, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    velocities = np.array(
        [
            [0.466203685, 0.43236573, 0.0],
            [0.466203685, 0.43236573, 0.0],
            [-0.93240737, -0.86473146, 0.0],
        ],
        dtype=np.float64,
    )
    return Scenario(
        name="figure_eight_3body",
        state=SimulationState(masses, positions, velocities, time=0.0),
        G=1.0,
        period=6.32591398,
    )