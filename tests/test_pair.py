import numpy as np

from lj.pair import lj_energy, lj_force_analytic, lj_force_autodiff


def test_minimum():
    """V(2^(1/6) sigma) = -epsilon — the LJ well bottom."""
    r_min = 2.0 ** (1.0 / 6.0)  # in units of sigma
    V = float(lj_energy(r_min, epsilon=1.0, sigma=1.0))
    assert V == -1.0 or np.isclose(V, -1.0, atol=1e-12, rtol=0)


def test_energy_vectorised():
    """lj_energy on an array equals stacked scalar calls."""
    r = np.linspace(0.95, 2.5, 20)
    V_vec = np.asarray(lj_energy(r, epsilon=1.5, sigma=1.1))
    V_loop = np.array([float(lj_energy(ri, epsilon=1.5, sigma=1.1)) for ri in r])
    assert np.allclose(V_vec, V_loop, atol=0, rtol=1e-15)
    assert V_vec.shape == r.shape


def test_force_zero_at_minimum_analytic():
    """f(2^(1/6) sigma) = 0 — derivative of V vanishes at the well."""
    r_min = 2.0 ** (1.0 / 6.0)
    f = float(lj_force_analytic(r_min, epsilon=1.0, sigma=1.0))
    assert abs(f) < 1e-10


def test_force_is_negative_gradient_analytic():
    """Headline FD test: f_analytic ≈ -dV/dr to 1e-6."""
    rng = np.random.default_rng(0)
    r = rng.uniform(0.9, 2.5, size=50)  # inside repulsive wall and well
    h = 1e-5
    V_plus = np.asarray(lj_energy(r + h))
    V_minus = np.asarray(lj_energy(r - h))
    fd = -(V_plus - V_minus) / (2.0 * h)
    f = np.asarray(lj_force_analytic(r))
    assert np.allclose(f, fd, atol=1e-6, rtol=1e-6)


def test_force_zero_at_minimum_autodiff():
    r_min = 2.0 ** (1.0 / 6.0)
    f = float(lj_force_autodiff(r_min, epsilon=1.0, sigma=1.0))
    assert abs(f) < 1e-10


def test_force_is_negative_gradient_autodiff():
    """FD test on the autodiff-derived force, same tolerance."""
    rng = np.random.default_rng(1)
    r = rng.uniform(0.9, 2.5, size=50)
    h = 1e-5
    V_plus = np.asarray(lj_energy(r + h))
    V_minus = np.asarray(lj_energy(r - h))
    fd = -(V_plus - V_minus) / (2.0 * h)
    f = np.asarray(lj_force_autodiff(r))
    assert np.allclose(f, fd, atol=1e-6, rtol=1e-6)


def test_analytic_matches_autodiff():
    """Hand-derived and jax.grad-derived forces agree to ~machine precision."""
    rng = np.random.default_rng(2)
    r = rng.uniform(0.9, 4.0, size=200)
    f_a = np.asarray(lj_force_analytic(r, epsilon=1.3, sigma=1.05))
    f_d = np.asarray(lj_force_autodiff(r, epsilon=1.3, sigma=1.05))
    assert np.allclose(f_a, f_d, atol=1e-12, rtol=1e-12)


def test_cutoff_zero_outside():
    """With rcut, energy and both forces are exactly 0 for r >= rcut."""
    rcut = 2.5
    r = np.array([rcut, rcut * 1.0001, rcut * 2.0, 10.0])
    V = np.asarray(lj_energy(r, rcut=rcut))
    f_a = np.asarray(lj_force_analytic(r, rcut=rcut))
    f_d = np.asarray(lj_force_autodiff(r, rcut=rcut))
    assert np.all(V == 0.0)
    assert np.all(f_a == 0.0)
    assert np.all(f_d == 0.0)


def test_cutoff_shift_continuous_at_rcut():
    """Shifted V → 0 from below as r → rcut⁻."""
    rcut = 2.5
    r = rcut * (1.0 - 10.0 ** np.arange(-3.0, -10.0, -1.0))  # 0.999*rc, ...
    V = np.asarray(lj_energy(r, rcut=rcut))
    assert np.all(np.isfinite(V))
    assert abs(V[-1]) < 1e-6  # very close to rcut → very close to 0


def test_cutoff_inside_force_unchanged():
    """Inside the cutoff, the force formula is the *unshifted* -dV_LJ/dr.
    (Energy is shifted by a constant; dV/dr is unaffected inside.)"""
    rng = np.random.default_rng(3)
    r = rng.uniform(0.9, 2.0, size=30)  # safely below rcut=2.5
    f_no_cutoff = np.asarray(lj_force_analytic(r))
    f_cutoff = np.asarray(lj_force_analytic(r, rcut=2.5))
    assert np.allclose(f_no_cutoff, f_cutoff, atol=1e-15, rtol=0)


def test_cutoff_fd_matches_force():
    """Headline FD test against the SHIFTED energy — both force paths."""
    rcut = 2.5
    rng = np.random.default_rng(4)
    r = rng.uniform(0.9, rcut - 0.05, size=50)  # stay inside the cutoff
    h = 1e-5
    V_plus = np.asarray(lj_energy(r + h, rcut=rcut))
    V_minus = np.asarray(lj_energy(r - h, rcut=rcut))
    fd = -(V_plus - V_minus) / (2.0 * h)
    f_a = np.asarray(lj_force_analytic(r, rcut=rcut))
    f_d = np.asarray(lj_force_autodiff(r, rcut=rcut))
    assert np.allclose(f_a, fd, atol=1e-6, rtol=1e-6)
    assert np.allclose(f_d, fd, atol=1e-6, rtol=1e-6)
