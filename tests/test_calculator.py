import numpy as np
import pytest
from ase import Atoms

from lj import LennardJones
from lj.pair import lj_energy


METHODS = ["analytic", "autodiff"]


def _ar_cluster_pbc(seed=0, n=8, box=6.0, min_spacing=0.95):
    """A small periodic Ar cluster with no near-overlapping atoms."""
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, box, size=(n, 3))
    # Reject and retry until min image distance > min_spacing
    for _ in range(100):
        d = positions[:, None, :] - positions[None, :, :]
        d -= box * np.round(d / box)
        dist = np.linalg.norm(d, axis=-1)
        np.fill_diagonal(dist, np.inf)
        if dist.min() > min_spacing:
            break
        positions = rng.uniform(0.0, box, size=(n, 3))
    return Atoms("Ar" * n, positions=positions, cell=[box, box, box], pbc=True)


@pytest.mark.parametrize("method", METHODS)
def test_dimer_energy_matches_pair(method):
    """Two atoms at separation sigma in a large non-periodic box → energy
    equals the (shifted) pair energy at that distance."""
    sigma = 1.0
    rcut = 2.5 * sigma
    atoms = Atoms("Ar2", positions=[[0.0, 0.0, 0.0], [sigma, 0.0, 0.0]],
                  cell=[20.0, 20.0, 20.0], pbc=False)
    atoms.calc = LennardJones(epsilon=1.0, sigma=sigma, rcut=rcut, method=method)
    expected = float(lj_energy(sigma, epsilon=1.0, sigma=sigma, rcut=rcut))
    assert atoms.get_potential_energy() == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_no_pairs_zero_energy(method):
    """Single atom in a big non-periodic box: no neighbours → E=0, F=0."""
    atoms = Atoms("Ar", positions=[[0.0, 0.0, 0.0]],
                  cell=[20.0, 20.0, 20.0], pbc=False)
    atoms.calc = LennardJones(method=method)
    assert atoms.get_potential_energy() == 0.0
    assert np.allclose(atoms.get_forces(), 0.0, atol=0)


@pytest.mark.parametrize("method", METHODS)
def test_forces_sum_to_zero(method):
    """Newton's third law: total force on the system is zero."""
    atoms = _ar_cluster_pbc(seed=0)
    atoms.calc = LennardJones(method=method)
    F = atoms.get_forces()
    assert np.allclose(F.sum(axis=0), 0.0, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_forces_are_negative_gradient_of_energy(method):
    """ASE-level FD test: per-atom forces ≈ -dE/dr to 1e-6.
    Exercises matscipy + PBC + JAX end-to-end."""
    atoms = _ar_cluster_pbc(seed=1)
    atoms.calc = LennardJones(method=method)
    F = atoms.get_forces()
    h = 1e-5
    F_num = np.zeros_like(F)
    pos0 = atoms.positions.copy()
    for k in range(len(atoms)):
        for a in range(3):
            pos = pos0.copy()
            pos[k, a] += h
            atoms.positions = pos
            E_plus = atoms.get_potential_energy()
            pos[k, a] -= 2.0 * h
            atoms.positions = pos
            E_minus = atoms.get_potential_energy()
            F_num[k, a] = -(E_plus - E_minus) / (2.0 * h)
    atoms.positions = pos0  # restore
    assert np.allclose(F, F_num, atol=1e-6, rtol=1e-6)


def test_two_methods_agree():
    """Analytic and autodiff calculator forces agree to ~machine precision."""
    atoms = _ar_cluster_pbc(seed=2)
    atoms.calc = LennardJones(method="analytic")
    F_a = atoms.get_forces()
    atoms.calc = LennardJones(method="autodiff")
    F_d = atoms.get_forces()
    assert np.allclose(F_a, F_d, atol=1e-12, rtol=1e-12)


def test_invalid_method_raises():
    with pytest.raises(ValueError):
        LennardJones(method="banana")


@pytest.mark.parametrize("method", METHODS)
def test_matches_ase_native(method):
    """Energy and forces agree with ASE's built-in LJ to ~1e-12 on a
    small periodic system (same epsilon, sigma, shifted cutoff)."""
    from ase.calculators.lj import LennardJones as ASELJ

    epsilon, sigma, rcut = 1.0, 1.0, 2.5

    atoms_ours = _ar_cluster_pbc(seed=7)
    atoms_ours.calc = LennardJones(epsilon=epsilon, sigma=sigma, rcut=rcut, method=method)
    E_ours = atoms_ours.get_potential_energy()
    F_ours = atoms_ours.get_forces()

    atoms_ase = atoms_ours.copy()
    atoms_ase.calc = ASELJ(epsilon=epsilon, sigma=sigma, rc=rcut, smooth=False)
    E_ase = atoms_ase.get_potential_energy()
    F_ase = atoms_ase.get_forces()

    assert E_ours == pytest.approx(E_ase, abs=1e-12, rel=1e-12)
    assert np.allclose(F_ours, F_ase, atol=1e-12, rtol=1e-12)
