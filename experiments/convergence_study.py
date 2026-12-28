from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbisim.scenarios import kepler_two_body
from orbisim.simulator import run_simulation

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    sc = kepler_two_body(eccentricity=0.4, semi_major_axis=1.0, total_mass=1.0, G=1.0)
    exact_r_rel = sc.state.positions[1] - sc.state.positions[0]

    configs = [
        ("euler", "Forward Euler", [1000, 2000, 4000, 8000, 16000], [1000, 2000, 4000, 8000, 16000], 1, "o", "#d62728"),
        ("verlet", "Velocity Verlet", [200, 400, 800, 1600, 3200, 6400], [400, 800, 1600, 3200], 2, "s", "#1f77b4"),
        ("rk4", "RK4", [200, 400, 800, 1600, 3200, 6400, 12800], [400, 800, 1600], 4, "^", "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    print("Measured log-log convergence slopes (Kepler e=0.4):")

    for method, label, all_steps, fit_steps, expected_order, marker, color in configs:
        dts = []
        errors = []
        for n_steps in all_steps:
            dt = sc.period / n_steps
            res = run_simulation(
                sc.state,
                dt=dt,
                n_steps=n_steps,
                method=method,
                G=sc.G,
                save_every=n_steps,
            )
            r_rel = res.final_state.positions[1] - res.final_state.positions[0]
            dts.append(dt)
            errors.append(np.linalg.norm(r_rel - exact_r_rel))

        dts_arr = np.asarray(dts)
        err_arr = np.asarray(errors)
        mask = np.isin(all_steps, fit_steps)
        slope, _ = np.polyfit(np.log(dts_arr[mask]), np.log(err_arr[mask]), deg=1)
        print(f"  {label:<16} slope = {slope:.3f} (expected {expected_order})")

        ax.loglog(dts_arr, err_arr, marker=marker, color=color, linewidth=1.8, label=f"{label} (slope = {slope:.2f})")

        # Dashed theoretical reference line anchored to the fit window midpoint
        ref_dts = dts_arr[mask]
        ref_errs = err_arr[mask]
        mid_idx = len(ref_dts) // 2
        ref_line = ref_errs[mid_idx] * (ref_dts / ref_dts[mid_idx]) ** expected_order
        ax.loglog(ref_dts, ref_line * 0.55, linestyle="--", color=color, alpha=0.55, linewidth=1.2)

    ax.set_xlabel(r"Time step $\Delta t$ (code units)")
    ax.set_ylabel(r"Final relative position error $\|\mathbf{r}_{\mathrm{num}}(T) - \mathbf{r}_{\mathrm{exact}}(T)\|$")
    ax.set_title("Integrator Convergence Study (Two-Body Kepler Orbit, e = 0.4)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(frameon=True)
    fig.tight_layout()

    out_path = FIG_DIR / "convergence_study.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()