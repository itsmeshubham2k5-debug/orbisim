from pathlib import Path
import numpy as np
import pytest

from orbisim.diagnostics import compute_min_pair_separation, compute_relative_energy_error
from orbisim.ensembles import Ensemble, load_ensemble, save_ensemble
from orbisim.initial_conditions import sample_virialized_cluster_ensemble
from orbisim.physics import compute_center_of_mass, compute_energy, compute_linear_momentum
from orbisim.reference import verify_reference_convergence
from orbisim.statistics import compare_distributions, fit_scaling_exponent, running_mean_and_sem


def test_virialized_cluster_invariants_and_spacing() -> None:
    states = sample_virialized_cluster_ensemble(
        n_members=6,
        n_bodies=3,
        virial_ratio=0.5,
        radius=1.0,
        softening=0.25,
        min_initial_separation=0.4,
        seed=123,
    )
    assert len(states) == 6
    for s in states:
        com = compute_center_of_mass(s.positions, s.masses)
        p = compute_linear_momentum(s.velocities, s.masses)
        k = 0.5 * float(np.sum(s.masses * np.sum(s.velocities**2, axis=1)))
        u = compute_energy(s.positions, s.velocities, s.masses, G=1.0, softening=0.25) - k
        min_sep = compute_min_pair_separation(s.positions[np.newaxis, :, :])

        assert np.linalg.norm(com) < 1e-13
        assert np.linalg.norm(p) < 1e-13
        assert np.isclose(k / abs(u), 0.5, atol=1e-12)
        assert min_sep >= 0.4 - 1e-12


def test_ensemble_save_load_roundtrip(tmp_path: Path) -> None:
    states = sample_virialized_cluster_ensemble(n_members=4, n_bodies=3, seed=5)
    ens = Ensemble(
        name="roundtrip_test",
        states=states,
        G=1.0,
        softening=0.25,
        metadata={"total_time": 2.0, "seed": 5},
    )
    saved_path = save_ensemble(ens, tmp_path / "sample.npz")
    loaded = load_ensemble(saved_path)

    assert loaded.name == ens.name
    assert loaded.G == ens.G
    assert loaded.softening == ens.softening
    assert loaded.metadata == ens.metadata
    assert len(loaded.states) == len(ens.states)
    for orig, rec in zip(ens.states, loaded.states):
        assert np.allclose(orig.masses, rec.masses)
        assert np.allclose(orig.positions, rec.positions)
        assert np.allclose(orig.velocities, rec.velocities)


def test_reference_self_convergence() -> None:
    state = sample_virialized_cluster_ensemble(n_members=1, n_bodies=3, seed=9)[0]
    metrics = verify_reference_convergence(
        state, total_time=1.0, base_ref_steps=200, method="rk4", G=1.0, softening=0.25
    )
    assert metrics["pos_diff"] < 1e-6
    assert metrics["max_rel_dE_fine"] < metrics["max_rel_dE_coarse"]


def test_diagnostics_and_statistics_helpers() -> None:
    with pytest.raises(ValueError):
        compute_relative_energy_error(np.array([0.0, 1.0]))

    samples = np.array([1.0, 3.0, 2.0, 6.0, 4.0])
    counts, means, sems = running_mean_and_sem(samples)
    assert np.array_equal(counts, np.array([1, 2, 3, 4, 5]))
    assert np.isnan(sems[0])
    assert np.isclose(means[-1], np.mean(samples))
    assert np.isclose(sems[-1], np.std(samples, ddof=1) / np.sqrt(len(samples)))

    ns = np.array([10.0, 40.0, 160.0, 640.0])
    slope, _ = fit_scaling_exponent(ns, 3.0 * ns ** (-0.5))
    assert np.isclose(slope, -0.5, atol=1e-12)

    comp = compare_distributions(np.array([1.0, 2.0, 5.0]), np.array([2.0, 3.0, 4.0]))
    assert np.isclose(comp["a_better_fraction"], 2.0 / 3.0)