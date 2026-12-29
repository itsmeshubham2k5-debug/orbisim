from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbisim.ensembles import Ensemble, compute_ensemble_final_errors, load_ensemble, run_ensemble
from orbisim.reference import verify_reference_convergence
from orbisim.statistics import compare_distributions, summarize_sample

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

    print("Verifying reference convergence on member 0 (RK4 1600 vs 3200 steps)...")
    ref_check = verify_reference_convergence(
        ensemble.states[0],
        total_time=total_time,
        base_ref_steps=1600,
        method="rk4",
        G=ensemble.G,
        softening=ensemble.softening,
    )
    print(
        f"  pos_diff={ref_check['pos_diff']:.3e}, vel_diff={ref_check['vel_diff']:.3e}, "
        f"dE_1600={ref_check['max_rel_dE_coarse']:.3e}, dE_3200={ref_check['max_rel_dE_fine']:.3e}"
    )
    print(
        f"  Note: checked on member 0 only; 1600-step reference applied to N={n_eval} subset."
    )

    ref_steps = 1600
    ref_run = run_ensemble(
        ensemble,
        dt=total_time / ref_steps,
        n_steps=ref_steps,
        method="rk4",
        save_every=ref_steps,
        track_energy_every_step=True,
    )

    runs = {
        "Euler (400 steps)": run_ensemble(
            ensemble,
            dt=total_time / 400,
            n_steps=400,
            method="euler",
            save_every=400,
            track_energy_every_step=True,
        ),
        "Verlet (400 steps)": run_ensemble(
            ensemble,
            dt=total_time / 400,
            n_steps=400,
            method="verlet",
            save_every=400,
            track_energy_every_step=True,
        ),
        "RK4 (100 steps)": run_ensemble(
            ensemble,
            dt=total_time / 100,
            n_steps=100,
            method="rk4",
            save_every=100,
            track_energy_every_step=True,
        ),
    }
    accel_evals = {
        "Euler (400 steps)": 400,
        "Verlet (400 steps)": 401,
        "RK4 (100 steps)": 400,
    }

    pos_errs: dict[str, np.ndarray] = {}
    print(
        f"\nApproximately matched-cost comparison (~400-401 accel evals/system, "
        f"N={n_eval}, T={total_time}):"
    )
    for label, res in runs.items():
        pe, _ = compute_ensemble_final_errors(res, ref_run)
        pe = np.maximum(pe, 1e-16)
        pos_errs[label] = pe
        s = summarize_sample(pe, seed=42)
        print(
            f"  {label:<18} ({accel_evals[label]} evals) "
            f"median={s.median:.3e} | IQR={s.iqr:.3e} | p95={s.p95:.3e}"
        )

    comp = compare_distributions(pos_errs["Verlet (400 steps)"], pos_errs["RK4 (100 steps)"])
    print(
        f"\nVerlet vs RK4: median ratio={comp['median_ratio_a_over_b']:.2f}x | "
        f"Verlet beats RK4 on {100.0 * comp['a_better_fraction']:.1f}% of systems"
    )

    labels = list(pos_errs.keys())
    data = [pos_errs[k] for k in labels]
    colors = ["#d62728", "#1f77b4", "#2ca02c"]
    rng = np.random.default_rng(7)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.8))

    bp = ax1.boxplot(data, tick_labels=labels, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.30)
    for idx, (vals, color) in enumerate(zip(data, colors), start=1):
        jitter = rng.uniform(-0.14, 0.14, size=vals.size)
        ax1.scatter(idx + jitter, vals, color=color, s=14, alpha=0.55)
    ax1.set_yscale("log")
    ax1.set_ylabel(r"Final position error $\|\mathbf{r}(T) - \mathbf{r}_{\mathrm{ref}}(T)\|$")
    ax1.set_title("Approx. Matched-Cost Error (~400–401 Accel Evals)")
    ax1.grid(True, axis="y", which="both", linestyle=":", alpha=0.45)

    v_err = pos_errs["Verlet (400 steps)"]
    r_err = pos_errs["RK4 (100 steps)"]
    lims = [min(v_err.min(), r_err.min()) * 0.6, max(v_err.max(), r_err.max()) * 1.6]
    ax2.loglog(r_err, v_err, "o", color="#1f77b4", alpha=0.65, markersize=5)
    ax2.loglog(lims, lims, "--", color="black", linewidth=1.2, label="Equal error (y = x)")
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel("RK4 (100 steps) final position error")
    ax2.set_ylabel("Verlet (400 steps) final position error")
    ax2.set_title("Member-by-Member Comparison (T = 2.0)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "ensemble_reference_comparison.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()