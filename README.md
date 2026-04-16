# lj — Lennard-Jones potential (JAX + ASE + matscipy)

A small, well-tested Lennard-Jones implementation:

- Energy `V(r) = 4ε[(σ/r)¹² − (σ/r)⁶]` written **once** in `jax.numpy`.
- Force is exposed via two co-existing paths:
  - `lj_force_analytic` — hand-derived `24ε(2(σ/r)¹² − (σ/r)⁶)/r`
  - `lj_force_autodiff` — `−jax.grad` of the energy
- ASE `Calculator` with `method="autodiff" | "analytic"`, using
  `matscipy.neighbours.neighbour_list` for vectorised neighbour iteration
  (no Python-level pair loop).
- All code runs unchanged on CPU today and on GPU/TPU when a JAX backend
  is installed (`jax[cuda12]`, `jax-metal`).

## Install

```fish
uv sync
```

## Quick example

```python
import numpy as np
from ase.build import bulk
from lj import LennardJones, lj_energy, lj_force_analytic, lj_force_autodiff

# 1. Pair primitive
r = np.linspace(0.95, 2.5, 5)
print(lj_energy(r))                              # V(r) at each distance
print(lj_force_analytic(r, rcut=2.5))            # f = -dV/dr (hand-derived)
print(lj_force_autodiff(r, rcut=2.5))            # f via jax.grad

# 2. ASE Atoms
a = 2.0**(1/6) * np.sqrt(2.0)                    # fcc Ar lattice in LJ units
atoms = bulk("Ar", "fcc", a=a, cubic=True).repeat((4, 4, 4))
atoms.calc = LennardJones(method="autodiff")     # or "analytic"
print(atoms.get_potential_energy(), atoms.get_forces().shape)
```

## Tests

```fish
uv run pytest -q                                 # 31 tests, ~10 s (incl. benchmarks)
uv run pytest tests/test_benchmark.py --benchmark-only
```

The headline finite-difference test compares each force path against
central differences of the energy at `1e-6` tolerance:

```
tests/test_pair.py::test_force_is_negative_gradient_analytic
tests/test_pair.py::test_force_is_negative_gradient_autodiff
tests/test_calculator.py::test_forces_are_negative_gradient_of_energy[analytic]
tests/test_calculator.py::test_forces_are_negative_gradient_of_energy[autodiff]
```

`test_analytic_matches_autodiff` and `test_two_methods_agree` pin the two
paths to ~`1e-12` of each other.

## Benchmarks

CPU, M-series Mac, JAX 0.10, float64. Lower is better.

### Bare pair force on 10⁶ distances

| method   |  median  |  ratio |
|:---------|---------:|-------:|
| analytic | 1.24 ms  |  1.0×  |
| autodiff | 4.56 ms  |  3.7×  |

### ASE calculator forces on 4×4×4 fcc Ar (256 atoms ≈ 6.5 k pairs)

`test_matches_ase_native` pins our energies and forces to ASE's native
calculator (with the same shifted cutoff) at `1e-12`, so the timings below
are like-for-like.

**Static positions (atoms don't move between calls):**

| method                                | median  | ratio |
|:--------------------------------------|--------:|------:|
| `lj.LennardJones(method="autodiff")`  | 2.57 ms | 1.0×  |
| `lj.LennardJones(method="analytic")`  | 2.60 ms | 1.01× |
| `ase.calculators.lj.LennardJones`     | 4.73 ms | 1.84× |

**Moving positions (atoms perturbed by ~0.5 Å each call — typical of MD /
geometry optimisation, forces both calculators to rebuild their neighbour
lists every step):**

| method                                | median   | ratio |
|:--------------------------------------|---------:|------:|
| `lj.LennardJones(method="autodiff")`  |  2.94 ms | 1.0×  |
| `lj.LennardJones(method="analytic")`  |  2.97 ms | 1.01× |
| `ase.calculators.lj.LennardJones`     | 22.98 ms | 7.83× |

**Takeaways:**

- Autodiff costs ~3.8× on the bare 1-D pair kernel but ~1 % at the ASE
  level — neighbour-list construction + scatter dominates. The autodiff
  path is essentially free in practice, and trivially correct.
- Both ASE-native and matscipy use linear-scaling neighbour lists in C
  (`scipy.spatial.cKDTree` and matscipy's linked cells respectively), so
  the comparison is fair. The static-positions ~1.84× advantage comes from
  matscipy's faster build plus our single vectorised JAX kernel replacing
  ASE's per-atom Python loop. (Native ASE also computes stress
  unconditionally; we don't.)
- The moving-positions ~7.8× advantage is the realistic one for MD or
  geometry optimisation: ASE's `NeighborList.skin` cache is invalidated
  every step (every atom moved further than the 0.3 Å skin), forcing a
  full rebuild plus the Python atom loop on every call.
- Our calculator pads the matscipy neighbour-list arrays to a stable
  maximum size so JAX's JIT cache hits across calls where `n_pairs`
  fluctuates — without this, every call hit a different shape and JAX
  recompiled, costing ~80 ms / call. Padded entries are masked by the
  cutoff in `lj_energy` / `lj_force_analytic`, so they contribute nothing
  to energy, forces, or gradients.

## Project layout

```
src/lj/
  pair.py         lj_energy, lj_force_analytic, lj_force_autodiff
  calculator.py   LennardJones (ASE) using matscipy + JAX autodiff/scatter
tests/
  test_pair.py        unit + finite-difference tests on the primitive
  test_calculator.py  ASE/matscipy tests, parametrised over method
  test_benchmark.py   pytest-benchmark for both paths
```

## Going to GPU

```fish
# CUDA 12 Linux box:
uv add "jax[cuda12]"
# Apple Silicon (experimental):
uv add jax-metal
```

No source change required.
