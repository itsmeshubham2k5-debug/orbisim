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
        name="virialized_3body_softened",
        states=states,
        G=1.0,
        softening=softening,
        metadata={
            "n_members": n_members,
            "n_bodies": n_bodies,
            "virial_ratio": 0.5,
            "radius": 1.0,
            "min_initial_separation": 0.4,
            "total_time": total_time,
            "seed": seed,
        },
    )
    out = save_ensemble(ensemble, DATA_PATH)
    print(f"Generated {n_members} virialized {n_bodies}-body systems (softening={softening}).")
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
