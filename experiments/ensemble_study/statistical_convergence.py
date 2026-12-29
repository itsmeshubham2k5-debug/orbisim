from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbisim.ensembles import load_ensemble, run_ensemble
from orbisim.statistics import fit_scaling_exponent, running_mean_and_sem, summarize_sample

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "docs" / "data" / "cluster_ensemble.npz"
FIG_DIR = ROOT_DIR / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Ensemble file not found at {DATA_PATH}. Run generate_ensemble.py first."
        )

    ensemble = load_ensemble(DATA_PATH)
    total_time = float(ensemble.metadata["total_time"])
    n_steps = 200
    dt = total_time / n_steps

    print(f"Running Velocity Verlet on {len(ensemble.states)} systems ({n_steps} steps)...")
    res = run_ensemble(
        ensemble,
        dt=dt,
        n_steps=n_steps,
        method="verlet",
        save_every=n_steps,
        track_energy_every_step=True,
    )

    metric = res.max_rel_energy_errors
    stats = summarize_sample(metric, n_resamples=2000, seed=42)
    counts, run_mean, run_sem = running_mean_and_sem(metric)

    fit_mask = counts >= 10
    slope, _ = fit_scaling_exponent(counts[fit_mask], run_sem[fit_mask])

    print("Exploratory scaling of all-step max |dE/E0| across ensemble:")
    print(f"  N = {stats.n} | mean = {stats.mean:.3e} | std = {stats.std:.3e}")
    print(f"  95% bootstrap CI = [{stats.ci95_low:.3e}, {stats.ci95_high:.3e}]")
    print(
        f"  SEM scaling slope (N >= 10) = {slope:.3f} "
        "(theoretical -0.500; exploratory, single-order cumulative sample)"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    valid = counts >= 2
    ax1.plot(counts[valid], run_mean[valid], color="#1f77b4", linewidth=1.8, label="Running mean")
    ax1.fill_between(
        counts[valid],
        run_mean[valid] - run_sem[valid],
        run_mean[valid] + run_sem[valid],
        color="#1f77b4",
        alpha=0.22,
        label=r"$\pm 1$ SEM",
    )
    ax1.axhline(stats.mean, color="black", linestyle="-", linewidth=1.0, alpha=0.7, label="Final mean")
    ax1.axhline(stats.ci95_low, color="#2ca02c", linestyle="--", linewidth=1.0, label="95% bootstrap CI")
    ax1.axhline(stats.ci95_high, color="#2ca02c", linestyle="--", linewidth=1.0)
    ax1.set_xlabel("Ensemble size N")
    ax1.set_ylabel(r"Mean $\max_{\mathrm{steps}}\,|\Delta E / E_0|$")
    ax1.set_title("Running Mean of All-Step Energy Error (Verlet)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=True)

    ns_fit = counts[fit_mask]
    sem_fit = run_sem[fit_mask]
    ref_line = sem_fit[0] * (ns_fit / ns_fit[0]) ** (-0.5)
    ax2.loglog(ns_fit, sem_fit, color="#1f77b4", linewidth=1.8, label=f"Measured SEM (slope={slope:.2f})")
    ax2.loglog(ns_fit, ref_line, "--", color="#d62728", linewidth=1.4, label=r"Reference $N^{-0.5}$")
    ax2.set_xlabel("Ensemble size N")
    ax2.set_ylabel("Standard error of the mean (SEM)")
    ax2.set_title("Exploratory SEM Scaling (Single-Order Sample)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "ensemble_statistical_convergence.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()