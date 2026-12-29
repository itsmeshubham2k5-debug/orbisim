from pathlib import Path

from orbisim.ensembles import Ensemble, save_ensemble
from orbisim.initial_conditions import sample_virialized_cluster_ensemble

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
DATA_PATH = ROOT_DIR / "docs" / "data" / "cluster_ensemble.npz"


def main() -> None:
    n_members = 128
    n_bodies = 3
    softening = 0.25
    total_time = 2.0
    seed = 42

    states = sample_virialized_cluster_ensemble(
        n_members=n_members,
        n_bodies=n_bodies,
        virial_ratio=0.5,
        radius=1.0,
        softening=softening,
        G=1.0,
        min_initial_separation=0.4,
        seed=seed,
    )
    ensemble = Ensemble(
        name="softened_3body_q05",
        states=states,
        G=1.0,
        softening=softening,
        metadata={
            "n_members": n_members,
            "n_bodies": n_bodies,
            "initial_virial_ratio": 0.5,
            "virial_ratio": 0.5,
            "radius": 1.0,
            "min_initial_separation": 0.4,
            "total_time": total_time,
            "seed": seed,
            "description": (
                "Randomly generated, softened 3-body initial conditions scaled to "
                "an initial virial ratio of Q = 0.5 (not guaranteed virial equilibrium)."
            ),
        },
    )
    out = save_ensemble(ensemble, DATA_PATH)
    print(
        f"Generated {n_members} randomly sampled, softened {n_bodies}-body initial "
        f"conditions scaled to Q = 0.5 (softening={softening})."
    )
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()