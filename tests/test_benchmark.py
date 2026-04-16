"""Compare runtime of analytic vs autodiff force paths.

Run with:
    uv run pytest tests/test_benchmark.py --benchmark-only
"""
import jax
import numpy as np
import pytest
from ase.build import bulk

from lj import LennardJones, lj_force_analytic, lj_force_autodiff


# ---- pair-distance level -----------------------------------------------------

@pytest.fixture(scope="module")
def big_r():
    rng = np.random.default_rng(0)
    return jax.numpy.asarray(rng.uniform(0.9, 2.5, size=1_000_000))


@pytest.mark.benchmark(group="pair_force_1e6")
def test_pair_analytic(benchmark, big_r):
    # warm-up (JIT-compile, dispatch)
    f = lj_force_analytic(big_r, rcut=2.5)
    f.block_until_ready()

    def run():
        out = lj_force_analytic(big_r, rcut=2.5)
        out.block_until_ready()
        return out

    benchmark(run)


@pytest.mark.benchmark(group="pair_force_1e6")
def test_pair_autodiff(benchmark, big_r):
    f = lj_force_autodiff(big_r, rcut=2.5)
    f.block_until_ready()

    def run():
        out = lj_force_autodiff(big_r, rcut=2.5)
        out.block_until_ready()
        return out

    benchmark(run)


# ---- ASE calculator level ----------------------------------------------------

@pytest.fixture(scope="module")
def fcc_ar():
    # 4x4x4 fcc Ar = 256 atoms, lattice ≈ 2^(1/6) * sqrt(2) sigma in LJ units.
    a = 2.0 ** (1.0 / 6.0) * np.sqrt(2.0)
    atoms = bulk("Ar", "fcc", a=a, cubic=True).repeat((4, 4, 4))
    return atoms


@pytest.mark.benchmark(group="ase_force_fcc256")
def test_ase_analytic(benchmark, fcc_ar):
    atoms = fcc_ar.copy()
    atoms.calc = LennardJones(method="analytic")
    atoms.get_forces()  # warm-up: JIT compile

    def run():
        atoms.calc.results = {}  # invalidate cache so calculate() re-runs
        return atoms.get_forces()

    benchmark(run)


@pytest.mark.benchmark(group="ase_force_fcc256")
def test_ase_autodiff(benchmark, fcc_ar):
    atoms = fcc_ar.copy()
    atoms.calc = LennardJones(method="autodiff")
    atoms.get_forces()

    def run():
        atoms.calc.results = {}
        return atoms.get_forces()

    benchmark(run)


@pytest.mark.benchmark(group="ase_force_fcc256")
def test_ase_native(benchmark, fcc_ar):
    """ASE's built-in pure-Python LJ calculator (ase.neighborlist + Python loop)."""
    from ase.calculators.lj import LennardJones as ASELJ

    atoms = fcc_ar.copy()
    atoms.calc = ASELJ(epsilon=1.0, sigma=1.0, rc=2.5, smooth=False)
    atoms.get_forces()  # warm-up: build neighbour list once

    def run():
        atoms.calc.results = {}
        return atoms.get_forces()

    benchmark(run)


# ---- moving-atoms variant: exercises neighbour-list rebuild every step --------
# In real MD/optimisation atoms move every step, so the `skin`-based caching
# in ase.neighborlist gets invalidated. This is the apples-to-apples comparison
# vs matscipy, which we rebuild every call regardless.

@pytest.fixture(scope="module")
def fcc_ar_with_displacements():
    a = 2.0 ** (1.0 / 6.0) * np.sqrt(2.0)
    atoms = bulk("Ar", "fcc", a=a, cubic=True).repeat((4, 4, 4))
    rng = np.random.default_rng(0)
    # Displacements per call ~ 0.5 Å > ASE's default skin (0.3 Å), so the
    # neighbour list must rebuild. Same RNG seed used in every benchmark.
    deltas = rng.normal(scale=0.5, size=(64, len(atoms), 3))
    return atoms, deltas


def _moving_run_factory(atoms, deltas, calc):
    atoms.calc = calc
    atoms.get_forces()  # warm-up
    counter = {"i": 0}
    base = atoms.positions.copy()

    def run():
        atoms.positions = base + deltas[counter["i"] % len(deltas)]
        counter["i"] += 1
        atoms.calc.results = {}
        return atoms.get_forces()

    return run


@pytest.mark.benchmark(group="ase_force_fcc256_moving")
def test_ase_analytic_moving(benchmark, fcc_ar_with_displacements):
    atoms, deltas = fcc_ar_with_displacements
    benchmark(_moving_run_factory(atoms.copy(), deltas, LennardJones(method="analytic")))


@pytest.mark.benchmark(group="ase_force_fcc256_moving")
def test_ase_autodiff_moving(benchmark, fcc_ar_with_displacements):
    atoms, deltas = fcc_ar_with_displacements
    benchmark(_moving_run_factory(atoms.copy(), deltas, LennardJones(method="autodiff")))


@pytest.mark.benchmark(group="ase_force_fcc256_moving")
def test_ase_native_moving(benchmark, fcc_ar_with_displacements):
    from ase.calculators.lj import LennardJones as ASELJ

    atoms, deltas = fcc_ar_with_displacements
    benchmark(_moving_run_factory(atoms.copy(), deltas,
                                  ASELJ(epsilon=1.0, sigma=1.0, rc=2.5, smooth=False)))
