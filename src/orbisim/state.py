from dataclasses import dataclass
import numpy as np


@dataclass
class SimulationState:
    masses: np.ndarray      # shape (N,)
    positions: np.ndarray   # shape (N, 3)
    velocities: np.ndarray  # shape (N, 3)
    time: float = 0.0

    def __post_init__(self) -> None:
        self.masses = np.asarray(self.masses, dtype=np.float64)
        self.positions = np.asarray(self.positions, dtype=np.float64)
        self.velocities = np.asarray(self.velocities, dtype=np.float64)

        if self.masses.ndim != 1:
            raise ValueError(f"masses must be 1D (N,), got {self.masses.shape}")
        n = self.masses.shape[0]
        if self.positions.shape != (n, 3):
            raise ValueError(f"positions must be ({n}, 3), got {self.positions.shape}")
        if self.velocities.shape != (n, 3):
            raise ValueError(f"velocities must be ({n}, 3), got {self.velocities.shape}")