import jax
import jax.numpy as jnp


def lj_energy(r, epsilon=1.0, sigma=1.0, rcut=None):
    """Truncated, energy-shifted Lennard-Jones pair energy.

    Inside rcut: V(r) - V(rcut). Outside rcut: 0. If rcut is None, the bare
    untruncated LJ.
    """
    r = jnp.asarray(r)
    sr6 = (sigma / r) ** 6
    V = 4.0 * epsilon * (sr6 * sr6 - sr6)
    if rcut is None:
        return V
    sr6c = (sigma / rcut) ** 6
    V_shift = 4.0 * epsilon * (sr6c * sr6c - sr6c)
    return jnp.where(r < rcut, V - V_shift, 0.0)


def lj_force_analytic(r, epsilon=1.0, sigma=1.0, rcut=None):
    """Hand-derived f = -dV/dr = 24 eps (2 (sigma/r)^12 - (sigma/r)^6) / r,
    masked to 0 outside rcut.
    """
    r = jnp.asarray(r)
    sr6 = (sigma / r) ** 6
    f = 24.0 * epsilon * (2.0 * sr6 * sr6 - sr6) / r
    if rcut is None:
        return f
    return jnp.where(r < rcut, f, 0.0)


def _energy_sum(r, epsilon, sigma, rcut):
    return lj_energy(r, epsilon, sigma, rcut).sum()


_grad_energy_sum = jax.grad(_energy_sum, argnums=0)


def lj_force_autodiff(r, epsilon=1.0, sigma=1.0, rcut=None):
    """f = -dV/dr derived from lj_energy via jax.grad."""
    r = jnp.asarray(r, dtype=jnp.float64)
    return -_grad_energy_sum(r, epsilon, sigma, rcut)
