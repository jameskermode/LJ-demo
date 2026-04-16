import jax

jax.config.update("jax_enable_x64", True)

from .pair import lj_energy, lj_force_analytic, lj_force_autodiff  # noqa: E402
from .calculator import LennardJones  # noqa: E402

lj_force = lj_force_autodiff  # default convenience alias

__all__ = [
    "lj_energy",
    "lj_force",
    "lj_force_analytic",
    "lj_force_autodiff",
    "LennardJones",
]
