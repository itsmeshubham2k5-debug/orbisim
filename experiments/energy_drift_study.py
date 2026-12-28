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
    sc = kepler_two_body(eccentricity=0.5, semi_major_axis=1.0, total_mass=1.0, G=1.0)
    n_orbits = 300
    samples_per_orbit = 10
    orbits = np.arange(1, n_orbits + 1)

    runs = [
        ("euler", "Forward Euler (dt = T/400)", 400, "#d62728"),
        ("verlet", "Velocity Verlet (dt = T/400)", 400, "#1f77b4"),
        ("rk4", "RK4 (dt = T/100)", 100, "#2ca02c"),
    ]

    fig, ax = plt.subplots(figsize=(8.8, 5.2))
    print(f"300-orbit energy drift (Kepler e=0.5, 400 force evals/orbit):")

    for method, label, steps_per_orbit, color in runs:
        print(f"  Running {method}...")
        dt = sc.period / steps_per_orbit
        n_steps = n_orbits * steps_per_orbit
        save_every = steps_per_orbit // samples_per_orbit

        res = run_simulation(
            sc.state,
            dt=dt,
            n_steps=n_steps,
            method=method,
            G=sc.G,
            save_every=save_every,
        )

        rel_dE = np.abs((res.energies - res.energies[0]) / res.energies[0])
        per_orbit_max = rel_dE[1:].reshape(n_orbits, samples_per_orbit).max(axis=1)
        per_orbit_max = np.maximum(per_orbit_max, 1e-16)
        print(f"    Orbit 1 peak |dE/E0| = {per_orbit_max[0]:.3e} | Orbit {n_orbits} peak = {per_orbit_max[-1]:.3e}")

        ax.semilogy(orbits, per_orbit_max, color=color, linewidth=1.8, label=label)

    ax.set_xlabel("Orbital period number")
    ax.set_ylabel(r"Peak relative energy error $\max\,|\Delta E / E_0|$ per orbit")
    ax.set_title("Long-Term Energy Drift at Matched Cost (400 Force Evals/Orbit, e = 0.5)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(frameon=True)
    fig.tight_layout()

    out_path = FIG_DIR / "energy_drift_study.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()