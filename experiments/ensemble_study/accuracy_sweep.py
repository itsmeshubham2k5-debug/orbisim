from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbisim.ensembles import Ensemble, compute_ensemble_final_errors, load_ensemble, run_ensemble
from orbisim.statistics import fit_scaling_exponent

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "docs" / "data" / "cluster_ensemble.npz"
FIG_DIR = ROOT_DIR / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Ensemble file not found at {DATA_PATH}. Run generate_ensemble.py first."
        )

    full_ensemble = load_ensemble(DATA_PATH)
    n_eval = min(64, len(full_ensemble.states))
    ensemble = Ensemble(
        name=full_ensemble.name,
        states=full_ensemble.states[:n_eval],
        G=full_ensemble.G,
        softening=full_ensemble.softening,
        metadata=full_ensemble.metadata,
    )
    total_time = float(full_ensemble.metadata["total_time"])

    ref_steps = 1600
    print(f"Computing RK4 reference ({n_eval} members, {ref_steps} steps, T={total_time})...")
    ref_run = run_ensemble(
        ensemble,
        dt=total_time / ref_steps,
        n_steps=ref_steps,
        method="rk4",
        save_every=ref_steps,
        track_energy_every_step=True,
    )

    step_counts = [50, 100, 200, 400]
    configs = [
        ("euler", "Forward Euler", 1, "o", "#d62728"),
        ("verlet", "Velocity Verlet", 2, "s", "#1f77b4"),
        ("rk4", "RK4", 4, "^", "#2ca02c"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))
    print(f"Ensemble median accuracy sweep (N={n_eval} systems, T={total_time}, all-step energy error):")

    for method, label, expected_order, marker, color in configs:
        print(f"  Sweeping {method}...")
        dts = np.array([total_time / s for s in step_counts], dtype=np.float64)
        pos_q25, pos_med, pos_q75 = [], [], []
        dE_q25, dE_med, dE_q75 = [], [], []

        for n_steps in step_counts:
            dt = total_time / n_steps
            run_res = run_ensemble(
                ensemble,
                dt=dt,
                n_steps=n_steps,
                method=method,
                save_every=n_steps,
                track_energy_every_step=True,
            )
            pos_err, _ = compute_ensemble_final_errors(run_res, ref_run)
            dE = np.maximum(run_res.max_rel_energy_errors, 1e-16)
            pos_err = np.maximum(pos_err, 1e-16)

            q25, med, q75 = np.percentile(pos_err, [25.0, 50.0, 75.0])
            pos_q25.append(q25)
            pos_med.append(med)
            pos_q75.append(q75)

            eq25, emed, eq75 = np.percentile(dE, [25.0, 50.0, 75.0])
            dE_q25.append(eq25)
            dE_med.append(emed)
            dE_q75.append(eq75)

        pos_med_arr = np.asarray(pos_med)
        slope, _ = fit_scaling_exponent(dts[-3:], pos_med_arr[-3:])
        print(f"    {label:<16} median pos-error slope = {slope:.3f} (expected {expected_order})")
        print(f"      median all-step max|dE/E0| ({step_counts[-1]} steps) = {dE_med[-1]:.3e}")

        ax1.loglog(dts, pos_med_arr, marker=marker, color=color, linewidth=1.8, label=f"{label} (slope={slope:.2f})")
        ax1.fill_between(dts, pos_q25, pos_q75, color=color, alpha=0.14)

        ax2.loglog(dts, dE_med, marker=marker, color=color, linewidth=1.8, label=label)
        ax2.fill_between(dts, dE_q25, dE_q75, color=color, alpha=0.14)

    ax1.set_xlabel(r"Time step $\Delta t$")
    ax1.set_ylabel(r"Final position error $\|\mathbf{r}(T) - \mathbf{r}_{\mathrm{ref}}(T)\|$ (median, IQR)")
    ax1.set_title(f"Ensemble Trajectory Error vs. Step Size (N={n_eval})")
    ax1.grid(True, which="both", linestyle=":", alpha=0.45)
    ax1.legend(frameon=True)

    ax2.set_xlabel(r"Time step $\Delta t$")
    ax2.set_ylabel(r"Max relative energy error $\max_{\mathrm{steps}}|\Delta E / E_0|$ (median, IQR)")
    ax2.set_title(f"All-Step Energy Error vs. Step Size (N={n_eval})")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "ensemble_accuracy_sweep.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()