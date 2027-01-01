"""Tree-level bispectrum written out directly from its definition (docs/conventions.md), for the tests."""
import numpy as np


def _normalised(z, nz):
    """n(z) normalised with the trapezoidal rule.

    Parameters
    ----------
    z, nz : array
        Redshift grid and distribution.
    """
    return nz / np.trapezoid(nz, z)


def window(tracer, backend):
    """Radial window per unit redshift times the linear bias: b1 n(z) for number counts, the lensing efficiency
    3/2 Omega_m H0^2 (1 + z) / H chi int_z dz' n(z') (1 - chi / chi') for shear. Without photo-z shift, IA,
    magnification or shear bias.

    Parameters
    ----------
    tracer : NumberCounts or Shear
        Tracer.
    backend : Backend
        Cosmology backend.
    """
    z = tracer.z
    nz = _normalised(z, tracer.nz)
    if hasattr(tracer, "bias"):
        return tracer.bias.values["b1"] * nz
    chi = backend.chi(z)
    W = np.empty_like(z)
    for i in range(len(z)):
        W[i] = np.trapezoid(nz[i:] * (1 - chi[i] / chi[i:]), z[i:])
    return 1.5 * backend.Omega_m * backend.H(0.0)**2 * (1 + z) / backend.H(z) * chi * W


def _second_order(tracer, la, lb, lc):
    """2 Z2 of the quadratic leg c: 2 b1 F2 + b2 + bs2 (mu^2 - 1/3) for galaxies, 2 F2 for shear.

    Parameters
    ----------
    tracer : NumberCounts or Shear
        Tracer of the quadratic leg.
    la, lb, lc : array
        Lengths l + 1/2 of the two linear legs and of the quadratic one.
    """
    mu = (lc**2 - la**2 - lb**2) / (2 * la * lb)
    F2 = 5 / 7 + 0.5 * mu * (la / lb + lb / la) + 2 / 7 * mu**2
    if not hasattr(tracer, "bias"):
        return 2 * F2
    p = tracer.bias.values
    return 2 * p["b1"] * F2 + p["b2"] + p["bs2"] * (mu**2 - 1 / 3)


def bispectrum_direct(backend, tracers, l1, l2, l3):
    """B = sum_z dz H^2 / chi^4 n_1 n_2 n_3 sum_c 2 Z2_c(l_a, l_b) b1_a b1_b P(k_a) P(k_b), with n the n(z) (or the
    lensing efficiency), c the quadratic leg, a and b the linear ones and k = (l + 1/2) / chi.

    Parameters
    ----------
    backend : Backend
        Cosmology backend.
    tracers : tuple of 3 NumberCounts or Shear
        Tracers of the legs, without photo-z shift, IA, magnification or shear bias.
    l1, l2, l3 : array of int
        Multipoles.
    """
    z = tracers[0].z
    chi, Hz = backend.chi(z), backend.H(z)
    dz = np.gradient(z)
    dz[0], dz[-1] = dz[0] / 2, dz[-1] / 2                       # trapezoidal weights on a uniform grid
    W = [window(t, backend) for t in tracers]
    b1 = [t.bias.values["b1"] if hasattr(t, "bias") else 1.0 for t in tracers]
    ls = [np.asarray(l, dtype=float) + 0.5 for l in (l1, l2, l3)]
    B = np.zeros(len(ls[0]))
    for i in range(len(z)):
        P = [backend.pk(l / chi[i], z[i]) for l in ls]
        total = 0.0
        for c, (a, b) in ((0, (1, 2)), (1, (0, 2)), (2, (0, 1))):
            # the windows carry b1 on every leg: the quadratic leg's Z2 replaces its b1
            total = total + _second_order(tracers[c], ls[a], ls[b], ls[c]) / b1[c] * P[a] * P[b]
        B += dz[i] * Hz[i]**2 / chi[i]**4 * W[0][i] * W[1][i] * W[2][i] * total
    return B
