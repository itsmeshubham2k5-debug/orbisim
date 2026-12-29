from orbisim.diagnostics import compute_relative_energy_error, compute_state_errors
from orbisim.simulator import SimulationResult, run_simulation
from orbisim.state import SimulationState


def compute_reference_solution(
    initial_state: SimulationState,
    total_time: float,
    ref_steps: int,
    method: str = "rk4",
    G: float = 1.0,
    softening: float = 0.0,
    save_every: int | None = None,
) -> SimulationResult:
    """Integrate one initial condition at fine resolution to serve as a reference."""
    if total_time <= 0.0:
        raise ValueError("total_time must be positive")
    if ref_steps < 1:
        raise ValueError("ref_steps must be >= 1")

    dt = total_time / ref_steps
    actual_save_every = ref_steps if save_every is None else save_every
    return run_simulation(
        initial_state,
        dt=dt,
        n_steps=ref_steps,
        method=method,
        G=G,
        softening=softening,
        save_every=actual_save_every,
        track_energy_every_step=True,
    )


def verify_reference_convergence(
    initial_state: SimulationState,
    total_time: float,
    base_ref_steps: int,
    method: str = "rk4",
    G: float = 1.0,
    softening: float = 0.0,
) -> dict[str, float]:
    """Compare base_ref_steps vs 2 * base_ref_steps to quantify reference error."""
    coarse = compute_reference_solution(
        initial_state,
        total_time=total_time,
        ref_steps=base_ref_steps,
        method=method,
        G=G,
        softening=softening,
        save_every=None,
    )
    fine = compute_reference_solution(
        initial_state,
        total_time=total_time,
        ref_steps=2 * base_ref_steps,
        method=method,
        G=G,
        softening=softening,
        save_every=None,
    )
    pos_diff, vel_diff = compute_state_errors(coarse.final_state, fine.final_state)
    coarse_saved_dE = compute_relative_energy_error(coarse.energies)
    fine_saved_dE = compute_relative_energy_error(fine.energies)
    coarse_dE = (
        float(max(coarse_saved_dE))
        if coarse.max_rel_energy_error is None
        else float(coarse.max_rel_energy_error)
    )
    fine_dE = (
        float(max(fine_saved_dE))
        if fine.max_rel_energy_error is None
        else float(fine.max_rel_energy_error)
    )
    return {
        "pos_diff": pos_diff,
        "vel_diff": vel_diff,
        "max_rel_dE_coarse": coarse_dE,
        "max_rel_dE_fine": fine_dE,
    }


def compute_reference_ensemble(
    states: list[SimulationState],
    total_time: float,
    ref_steps: int,
    method: str = "rk4",
    G: float = 1.0,
    softening: float = 0.0,
    save_every: int | None = None,
) -> list[SimulationResult]:
    """Compute fine-resolution reference trajectories for every state in an ensemble."""
    return [
        compute_reference_solution(
            state,
            total_time=total_time,
            ref_steps=ref_steps,
            method=method,
            G=G,
            softening=softening,
            save_every=save_every,
        )
        for state in states
    ]