import jax
import jax.numpy as jnp
import numpy as np
from ase.calculators.calculator import Calculator, all_changes
from matscipy.neighbours import neighbour_list

from .pair import lj_energy, lj_force_analytic


def _total_energy(positions, cell, i, j, S, epsilon, sigma, rcut):
    D = positions[j] - positions[i] + S @ cell
    d = jnp.linalg.norm(D, axis=-1)
    return 0.5 * lj_energy(d, epsilon, sigma, rcut).sum()


def _forces_analytic(positions, cell, i, j, S, epsilon, sigma, rcut, n_atoms):
    D = positions[j] - positions[i] + S @ cell
    d = jnp.linalg.norm(D, axis=-1)
    f_mag = lj_force_analytic(d, epsilon, sigma, rcut)
    per_bond = -(f_mag / d)[:, None] * D
    return jax.ops.segment_sum(per_bond, i, num_segments=n_atoms)


_total_energy_jit = jax.jit(_total_energy)
_forces_autodiff_jit = jax.jit(jax.grad(_total_energy, argnums=0))
_forces_analytic_jit = jax.jit(_forces_analytic, static_argnames=("n_atoms",))


class LennardJones(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, epsilon=1.0, sigma=1.0, rcut=None, method="autodiff", **kwargs):
        super().__init__(**kwargs)
        if method not in ("autodiff", "analytic"):
            raise ValueError(f"method must be 'autodiff' or 'analytic', got {method!r}")
        self.epsilon = float(epsilon)
        self.sigma = float(sigma)
        self.rcut = float(2.5 * sigma if rcut is None else rcut)
        self.method = method
        # Pad neighbour-list arrays to a stable size so JAX's JIT cache hits
        # across calls where n_pairs fluctuates (typical MD/optimisation).
        self._max_pairs = 0

    def _padded_neighbours(self, atoms):
        """matscipy neighbour list, padded to a stable max length.

        Padded entries use a large-magnitude cell shift so the synthetic
        distance is ≫ rcut; the cutoff in lj_energy / lj_force_analytic then
        zeros their contribution (and zeros the gradient, since jax.grad
        respects the jnp.where False branch).
        """
        i, j, S = neighbour_list("ijS", atoms, self.rcut)
        n = len(i)
        if n > self._max_pairs:
            self._max_pairs = max(n + 64, int(n * 1.1))
        pad = self._max_pairs - n
        if pad > 0:
            i = np.concatenate([i, np.zeros(pad, dtype=i.dtype)])
            j = np.concatenate([j, np.zeros(pad, dtype=j.dtype)])
            S_pad = np.zeros((pad, 3), dtype=S.dtype)
            S_pad[:, 0] = 1_000  # huge shift → d ≫ rcut → masked by cutoff
            S = np.concatenate([S, S_pad])
        return i, j, S

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)

        i, j, S = self._padded_neighbours(atoms)
        n_atoms = len(atoms)
        positions = jnp.asarray(atoms.positions)
        cell = jnp.asarray(np.array(atoms.cell))
        i_j = jnp.asarray(i)
        j_j = jnp.asarray(j)
        S_j = jnp.asarray(S, dtype=positions.dtype)
        eps, sig, rc = self.epsilon, self.sigma, self.rcut

        energy = float(_total_energy_jit(positions, cell, i_j, j_j, S_j, eps, sig, rc))
        if self.method == "autodiff":
            forces = -np.asarray(
                _forces_autodiff_jit(positions, cell, i_j, j_j, S_j, eps, sig, rc)
            )
        else:
            forces = np.asarray(
                _forces_analytic_jit(
                    positions, cell, i_j, j_j, S_j, eps, sig, rc, n_atoms=n_atoms
                )
            )

        self.results = {"energy": energy, "forces": forces}
