from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from orbisim.scenarios import figure_eight_three_body
from orbisim.simulator import run_simulation

FIG_DIR = Path(__file__).resolve().parent.parent / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    sc = figure_eight_three_body()
    n_periods = 3
    steps_per_period = 6326  # dt ~ 0.001
    dt = sc.period / steps_per_period
    n_steps = n_periods * steps_per_period

    res = run_simulation(
        sc.state,
        dt=dt,
        n_steps=n_steps,
        method="verlet",
        G=sc.G,
        save_every=20,
    )

    pos_drift = float(np.linalg.norm(res.final_state.positions - sc.state.positions))
    rel_dE = np.maximum(np.abs((res.energies - res.energies[0]) / res.energies[0]), 1e-16)
    l_norm = np.maximum(np.linalg.norm(res.angular_momenta, axis=1), 1e-16)
    t_periods = res.times / sc.period

    print(f"Figure-8 (3 periods, Verlet dt={dt:.5f}):")
    print(f"  Final position drift = {pos_drift:.3e}")
    print(f"  Max |dE/E0|          = {np.max(rel_dE):.3e}")
    print(f"  Max ||L||            = {np.max(l_norm):.3e}")

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.25, 1.0]})

    for i in range(3):
        ax1.plot(res.positions[:, i, 0], res.positions[:, i, 1], color=colors[i], linewidth=1.8, alpha=0.85, label=f"Body {i + 1}")
        ax1.scatter(sc.state.positions[i, 0], sc.state.positions[i, 1], color=colors[i], s=55, edgecolor="black", zorder=5)

    ax1.set_aspect("equal", adjustable="box")
    ax1.set_xlabel("x (code units)")
    ax1.set_ylabel("y (code units)")
    ax1.set_title("Figure-8 Three-Body Orbit (3 Periods)")
    ax1.grid(True, linestyle=":", alpha=0.45)
    ax1.legend(frameon=True, loc="upper right")

    ax2.semilogy(t_periods, rel_dE, color="#1f77b4", linewidth=1.4, label=r"$|\Delta E / E_0|$")
    ax2.semilogy(t_periods, l_norm, color="#9467bd", linewidth=1.2, alpha=0.85, label=r"$\|\mathbf{L}(t)\|$")
    ax2.set_xlabel("Time (orbital periods)")
    ax2.set_ylabel("Diagnostic magnitude")
    ax2.set_title("Conservation Over 3 Periods (Velocity Verlet)")
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)
    ax2.legend(frameon=True)

    fig.tight_layout()
    out_path = FIG_DIR / "figure8_demo.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()