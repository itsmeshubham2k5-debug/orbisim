from dataclasses import dataclass, field
import json
from pathlib import Path
import time
import numpy as np

from orbisim.diagnostics import summarize_result
from orbisim.simulator import run_simulation
from orbisim.state import SimulationState


@dataclass
class Ensemble:
    name: str
    states: list[SimulationState]
    G: float = 1.0
    softening: float = 0.0
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass
class EnsembleRunResult:
    method: str
    dt: float
    n_steps: int
    final_positions: np.ndarray
    final_velocities: np.ndarray
    final_times: np.ndarray
    max_rel_energy_errors: np.ndarray
    final_rel_energy_errors: np.ndarray
    max_momentum_drifts: np.ndarray
    max_angular_momentum_drifts: np.ndarray
    max_com_drifts: np.ndarray
    min_pair_separations: np.ndarray
    runtimes_sec: np.ndarray


def save_ensemble(ensemble: Ensemble, path: str | Path) -> Path:
    """Save an Ensemble to a portable .npz file without Python pickling."""
    if not ensemble.states:
        raise ValueError("Cannot save an empty ensemble")

    out_path = Path(path)
    if out_path.suffix != ".npz":
        out_path = out_path.with_suffix(".npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    masses = np.stack([s.masses for s in ensemble.states], axis=0)
    positions = np.stack([s.positions for s in ensemble.states], axis=0)
    velocities = np.stack([s.velocities for s in ensemble.states], axis=0)
    times = np.array([s.time for s in ensemble.states], dtype=np.float64)

    np.savez(
        out_path,
        name=np.array(ensemble.name),
        G=np.array(ensemble.G, dtype=np.float64),
        softening=np.array(ensemble.softening, dtype=np.float64),
        metadata_json=np.array(json.dumps(ensemble.metadata)),
        masses=masses,
        positions=positions,
        velocities=velocities,
        times=times,
    )
    return out_path


def load_ensemble(path: str | Path) -> Ensemble:
    """Load an Ensemble saved with save_ensemble (allow_pickle=False)."""
    in_path = Path(path)
    with np.load(in_path, allow_pickle=False) as data:
        name = str(data["name"].item())
        G = float(data["G"].item())
        softening = float(data["softening"].item())
        metadata = json.loads(str(data["metadata_json"].item()))
        masses = data["masses"]
        positions = data["positions"]
        velocities = data["velocities"]
        times = data["times"]

    states = [
        SimulationState(masses[i], positions[i], velocities[i], time=float(times[i]))
        for i in range(masses.shape[0])
    ]
    return Ensemble(name=name, states=states, G=G, softening=softening, metadata=metadata)


def run_ensemble(
    ensemble: Ensemble,
    dt: float,
    n_steps: int,
    method: str = "verlet",
    save_every: int = 1,
    track_energy_every_step: bool = True,
) -> EnsembleRunResult:
    """Integrate every member of an ensemble and collect per-member diagnostics.

    When track_energy_every_step is True, max_rel_energy_errors tracks exact
    per-step extrema across steps 0..n_steps without saving every frame.
    """
    if not ensemble.states:
        raise ValueError("Cannot run an empty ensemble")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")

    n_members = len(ensemble.states)
    n_bodies = ensemble.states[0].positions.shape[0]

    final_positions = np.empty((n_members, n_bodies, 3), dtype=np.float64)
    final_velocities = np.empty((n_members, n_bodies, 3), dtype=np.float64)
    final_times = np.empty(n_members, dtype=np.float64)
    max_rel_dE = np.empty(n_members, dtype=np.float64)
    final_rel_dE = np.empty(n_members, dtype=np.float64)
    max_p = np.empty(n_members, dtype=np.float64)
    max_l = np.empty(n_members, dtype=np.float64)
    max_com = np.empty(n_members, dtype=np.float64)
    min_sep = np.empty(n_members, dtype=np.float64)
    runtimes = np.empty(n_members, dtype=np.float64)

    for idx, state in enumerate(ensemble.states):
        t0 = time.perf_counter()
        res = run_simulation(
            state,
            dt=dt,
            n_steps=n_steps,
            method=method,
            G=ensemble.G,
            softening=ensemble.softening,
            save_every=save_every,
            track_energy_every_step=track_energy_every_step,
        )
        runtimes[idx] = time.perf_counter() - t0
        diag = summarize_result(res)

        final_positions[idx] = res.final_state.positions
        final_velocities[idx] = res.final_state.velocities
        final_times[idx] = res.final_state.time
        max_rel_dE[idx] = diag.max_rel_energy_error
        final_rel_dE[idx] = diag.final_rel_energy_error
        max_p[idx] = diag.max_momentum_drift
        max_l[idx] = diag.max_angular_momentum_drift
        max_com[idx] = diag.max_com_drift
        min_sep[idx] = diag.min_pair_separation

    return EnsembleRunResult(
        method=method,
        dt=dt,
        n_steps=n_steps,
        final_positions=final_positions,
        final_velocities=final_velocities,
        final_times=final_times,
        max_rel_energy_errors=max_rel_dE,
        final_rel_energy_errors=final_rel_dE,
        max_momentum_drifts=max_p,
        max_angular_momentum_drifts=max_l,
        max_com_drifts=max_com,
        min_pair_separations=min_sep,
        runtimes_sec=runtimes,
    )


def compute_ensemble_final_errors(
    run_result: EnsembleRunResult,
    ref_result: EnsembleRunResult,
) -> tuple[np.ndarray, np.ndarray]:
    """Return member-wise Frobenius-norm (pos_errors, vel_errors) against a reference."""
    if run_result.final_positions.shape != ref_result.final_positions.shape:
        raise ValueError("run_result and ref_result must have matching shapes")
    pos_errors = np.linalg.norm(
        run_result.final_positions - ref_result.final_positions, axis=(1, 2)
    )
    vel_errors = np.linalg.norm(
        run_result.final_velocities - ref_result.final_velocities, axis=(1, 2)
    )
    return pos_errors, vel_errors