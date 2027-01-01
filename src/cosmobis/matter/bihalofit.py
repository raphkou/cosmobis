"""BiHalofit: fitting formula of the non-linear matter bispectrum (Takahashi et al. 2020)."""
import weakref

import numpy as np

from ..cosmology.backends import C_KM_S
from .base import MatterBispectrum
from .tree import f2_cyclic, tree_bispectrum

LN10 = np.log(10.0)


class BiHalofit(MatterBispectrum):
    """Dark-matter-only bispectrum of Takahashi et al. 2020, ApJ 895, 113 (arXiv:1911.07886), Appendix B.

    B = B_1h + B_3h, whose coefficients depend on sigma_8(z), Omega_m(z), the shape of the triangle and the halofit
    non-linear scale r_sigma(z) and slope n_eff(z) of the linear P(k) (formulae in bihalofit_bispectrum). Only the
    matter part of the bispectrum is replaced: fields with linear kernels L_1, L_2, L_3 get L_1 L_2 L_3 (B_BiHalofit -
    B_tree); the bias and IA quadratic terms stay at tree level. Tree level is used above z_max and where
    sigma(R) < 1 at all R. The linear P(k) of the backend is used everywhere, also in the tree-level terms.

    Parameters
    ----------
    z_max : float
        Tree level above this redshift.
    k : array, optional
        Wavenumbers of the sigma(R) integrals, in 1/Mpc; default 1e-4 to 1e3, the backend extrapolating P(k) beyond
        its own tables.
    R : array, optional
        Radii searched for sigma(r_sigma) = 1, in Mpc, increasing; default 1e-4 to 100.
    z_nodes : int or None
        Redshift nodes of the correction per bispectrum (interpolated in between, see docs/conventions.md); None
        computes it at every redshift of the tracer grid.
    block : int
        Triplets evaluated together; small blocks keep the temporary arrays in the processor cache.
    """
    separable = False
    nonlinear_pk = False

    def __init__(self, z_max=10.0, k=None, R=None, z_nodes=100, block=64):
        self.z_max = z_max
        self.k = np.logspace(-4, 3, 1400) if k is None else np.asarray(k, dtype=float)
        self.R = np.logspace(-4, 2, 600) if R is None else np.asarray(R, dtype=float)
        self.z_nodes, self.block = z_nodes, block
        self._z_cache = weakref.WeakKeyDictionary()     # {backend: {z: (r_sigma, n_eff, sigma8_z)}}

    def z_parameters(self, z, backend):
        """r_sigma (Mpc), n_eff, sigma_8(z), Omega_m(z) and the mask of the redshifts where the formula is used, as
        a dict of arrays on z. Kept for each backend and redshift.

        Parameters
        ----------
        z : array
            Redshifts.
        backend : Backend
            Cosmology backend.

        Returns
        -------
        dict
            'r_sigma', 'n_eff', 'sigma8_z', 'omega_m_z' (arrays on z), 'use' (bool array) and 'h' (float).
        """
        z = np.asarray(z, dtype=float)
        h = float(backend.H(0.0)) * C_KM_S / 100.0
        cache = self._z_cache.setdefault(backend, {})
        for zi in z:
            if zi not in cache:
                pk = backend.pk(self.k, zi)
                r_sigma, n_eff = nonlinear_scale(self.k, pk, self.R) if zi <= self.z_max else (np.nan, np.nan)
                cache[zi] = (r_sigma, n_eff, top_hat_sigma(self.k, pk, 8.0 / h))
        r_sigma, n_eff, sigma8_z = (np.array(x) for x in zip(*(cache[zi] for zi in z)))
        omega_m_z = backend.Omega_m * (1 + z)**3 * (backend.H(0.0) / backend.H(z))**2
        return {"r_sigma": r_sigma, "n_eff": n_eff, "sigma8_z": sigma8_z, "omega_m_z": omega_m_z,
                "use": np.isfinite(r_sigma), "h": h}

    def correction(self, L1, L2, L3, chi, pk1, pk2, pk3, z, backend):
        """B_BiHalofit - B_tree for matter on Limber triangles k_i = L_i / chi(z), in Mpc^6; zero where tree level is
        used. The shape of a triangle is the same at every redshift, so it is computed once per triplet.

        Parameters
        ----------
        L1, L2, L3 : array, shape (N,)
            l_i + 1/2 of the triplets.
        chi : array, shape (Nz,)
            Comoving distance in Mpc.
        pk1, pk2, pk3 : array, shape (N, Nz)
            Linear P(k_i, z) in Mpc^3.
        z : array, shape (Nz,)
            Redshifts.
        backend : Backend
            Cosmology backend; needs n_s.

        Returns
        -------
        array, shape (N, Nz)
            B_BiHalofit - B_tree.
        """
        if backend.n_s is None:
            raise ValueError("BiHalofit needs the backend's n_s (TabulatedBackend(..., n_s=...))")
        p = self.z_parameters(z, backend)
        out = np.zeros(np.shape(pk1))
        u = p["use"]
        if not u.any():
            return out
        coefficients = redshift_coefficients(p["n_eff"][u], p["sigma8_z"][u], p["omega_m_z"][u])
        log_scale = np.log(p["r_sigma"][u] / chi[u])                 # log q_i = log L_i + log(r_sigma / chi)
        r1, r2 = triangle_shape(L1, L2, L3)
        F = f2_cyclic(L1, L2, L3)
        for start in range(0, len(L1), self.block):
            rows = slice(start, start + self.block)
            log_q = [np.log(L[rows])[:, None] + log_scale for L in (L1, L2, L3)]
            P = [pk[rows][:, u] for pk in (pk1, pk2, pk3)]
            Fb = [x[rows, None] for x in F]
            B = halo_terms(log_q, P, r1[rows, None], r2[rows, None], Fb, coefficients, p["h"], backend.n_s)
            out[rows, u] = B - tree_bispectrum(None, None, None, *P, Fb)
        return out


def triangle_shape(k1, k2, k3):
    """Shape parameters r1 = k_min / k_max and r2 = (k_mid + k_min - k_max) / k_max of the triangles.

    Parameters
    ----------
    k1, k2, k3 : array
        Sides of the triangles (any common scale).

    Returns
    -------
    r1, r2 : array
        Shape parameters, shape of k1.
    """
    k_min = np.minimum(np.minimum(k1, k2), k3)
    k_max = np.maximum(np.maximum(k1, k2), k3)
    k_mid = k1 + k2 + k3 - k_min - k_max
    return k_min / k_max, (k_mid + k_min - k_max) / k_max


def redshift_coefficients(n_eff, sigma8_z, omega_m_z):
    """Coefficients of BiHalofit that depend only on the redshift (eqs. B4-B19 of the paper), as a dict.

    Parameters
    ----------
    n_eff : array
        Effective slope.
    sigma8_z : array
        sigma_8 at the redshift.
    omega_m_z : array
        Omega_m at the redshift.

    Returns
    -------
    dict
        Arrays of the shape of n_eff: 'a0' (log10 a_n without its r1 term), 'a_r1' (exponent of r1 in a_n), 'b',
        'c', 'alpha0', 'alpha_r2' (log10 alpha_n = alpha0 + alpha_r2 r2^2), 'beta' (beta_n without its r2 factor),
        'f', 'g', 'h', 'm', 'n', 'mu', 'nu', 'p', 'd', 'e'.
    """
    n, s = n_eff, np.log10(sigma8_z)
    return {"a0": -2.167 - 2.944 * s - 1.106 * s**2 - 2.865 * s**3, "a_r1": 10**(0.182 + 0.57 * n),
            "b": 10**(-3.428 - 2.681 * s + 1.624 * s**2 - 0.095 * s**3), "c": 10**(0.159 - 1.107 * n),
            "alpha0": -4.348 - 3.006 * n - 0.5745 * n**2, "alpha_r2": 10**(-0.9 + 0.2 * n),
            "beta": 10**(-1.731 - 2.845 * n - 1.4995 * n**2 - 0.2811 * n**3),
            "f": 10**(-10.533 - 16.838 * n - 9.3048 * n**2 - 1.8263 * n**3),
            "g": 10**(2.787 + 2.405 * n + 0.4577 * n**2), "h": 10**(-1.118 - 0.394 * n),
            "m": 10**(-2.605 - 2.434 * s + 5.71 * s**2), "n": 10**(-4.468 - 3.08 * s + 1.035 * s**2),
            "mu": 10**(15.312 + 22.977 * n + 10.9579 * n**2 + 1.6586 * n**3),
            "nu": 10**(1.347 + 1.246 * n + 0.4525 * n**2), "p": 10**(0.071 - 0.433 * n),
            "d": 10**(-0.483 + 0.892 * s - 0.086 * omega_m_z), "e": 10**(-0.632 + 0.646 * n)}


def halo_terms(log_q, P, r1, r2, F, c, h, n_s):
    """B_1h + B_3h from log q_i = log(k_i r_sigma), the linear P(k_i), the triangle shape and the redshift
    coefficients; all arguments broadcast together (e.g. triangles as (N, 1), redshifts as (Nz,)).

    Parameters
    ----------
    log_q : list of 3 array
        log(k_i r_sigma).
    P : list of 3 array
        Linear P(k_i), in Mpc^3.
    r1, r2 : array
        Shape parameters (triangle_shape).
    F : list of 3 array
        F2(k1, k2), F2(k2, k3), F2(k3, k1) (tree.f2_cyclic).
    c : dict
        redshift_coefficients.
    h : float
        H0 / (100 km/s/Mpc).
    n_s : float
        Scalar spectral index.

    Returns
    -------
    array
        B_1h + B_3h in Mpc^6.
    """
    a_n = np.exp(LN10 * (c["a0"] - 0.310 * np.exp(np.log(r1) * c["a_r1"])))
    alpha_n = np.minimum(np.exp(LN10 * (c["alpha0"] + c["alpha_r2"] * r2**2)), 1 - 2 / 3 * n_s)
    beta_n = c["beta"] * 10**(0.007 * r2)
    B_1h = 1.0 / h**6
    PE, damping = [], 1.0
    for lq, Pi in zip(log_q, P):
        q = np.exp(lq)
        B_1h = B_1h / ((a_n * np.exp(alpha_n * lq) + c["b"] * np.exp(beta_n * lq)) * (1 + 1 / (c["c"] * q)))
        # enhanced power spectrum P_E; its second term is in (Mpc/h)^3 in the paper
        PE.append((1 + c["f"] * q**2) / (1 + c["g"] * q + c["h"] * q**2) * Pi
                  + 1 / (c["m"] * np.exp(c["mu"] * lq) + c["n"] * np.exp(c["nu"] * lq)) / (1 + (c["p"] * q)**-3)
                  / h**3)
        damping = damping / (1 + c["e"] * q)
    q1, q2, q3 = (np.exp(lq) for lq in log_q)
    F12, F23, F31 = F
    B_3h = 2 * damping * ((F12 + c["d"] * q3) * PE[0] * PE[1] + (F23 + c["d"] * q1) * PE[1] * PE[2]
                          + (F31 + c["d"] * q2) * PE[2] * PE[0])
    return B_1h + B_3h


def bihalofit_bispectrum(k1, k2, k3, P1, P2, P3, r_sigma, n_eff, sigma8_z, omega_m_z, h, n_s, F=None):
    """BiHalofit matter bispectrum in Mpc^6, B = B_1h + B_3h with q_i = k_i r_sigma,
        B_1h = prod_i 1 / [(a_n q_i^alpha_n + b_n q_i^beta_n) (1 + 1 / (c_n q_i))],
        B_3h = 2 [(F2(k1, k2) + d_n q3) P_E(k1) P_E(k2) + 2 cyclic] prod_i 1 / (1 + e_n q_i),
        P_E(k) = (1 + f_n q^2) / (1 + g_n q + h_n q^2) P_lin(k) + 1 / (m_n q^mu_n + n_n q^nu_n) / (1 + (p_n q)^-3).
    The coefficients (eqs. B4-B19 of the paper) depend on sigma_8(z), n_eff, Omega_m(z) (redshift_coefficients) and
    on the triangle through r1 = k_min / k_max and r2 = (k_mid + k_min - k_max) / k_max (triangle_shape). B_1h and
    the second term of P_E are in (Mpc/h)^n in the paper and are converted to Mpc^n with h.

    Parameters
    ----------
    k1, k2, k3 : array
        Wavenumbers in 1/Mpc.
    P1, P2, P3 : array
        Linear P at k1, k2, k3, in Mpc^3.
    r_sigma : array
        Non-linear scale in Mpc, broadcast against k.
    n_eff : array
        Effective slope, broadcast against k.
    sigma8_z : array
        sigma_8 at the redshift, broadcast against k.
    omega_m_z : array
        Omega_m at the redshift, broadcast against k.
    h : float
        H0 / (100 km/s/Mpc).
    n_s : float
        Scalar spectral index.
    F : tuple of 3 array, optional
        f2_cyclic(k1, k2, k3), if already computed.

    Returns
    -------
    array
        B in Mpc^6, shape of k1.
    """
    r1, r2 = triangle_shape(k1, k2, k3)
    F = f2_cyclic(k1, k2, k3) if F is None else F
    log_q = [np.log(k * r_sigma) for k in (k1, k2, k3)]
    return halo_terms(log_q, [P1, P2, P3], r1, r2, F, redshift_coefficients(n_eff, sigma8_z, omega_m_z), h, n_s)


def nonlinear_scale(k, pk, R):
    """Halofit non-linear scale r_sigma, with sigma(r_sigma) = 1 for a Gaussian filter,
    sigma^2(R) = int dln k Delta^2(k) exp(-k^2 R^2), and slope n_eff = -3 - dln sigma^2 / dln R at r_sigma.
    (nan, nan) if sigma(R) < 1 at all R.

    Parameters
    ----------
    k : array
        Wavenumbers, in 1/Mpc.
    pk : array
        Linear P(k), in Mpc^3.
    R : array
        Radii searched, in Mpc, increasing.

    Returns
    -------
    r_sigma : float
        In Mpc.
    n_eff : float
        Effective slope.
    """
    lnk, delta2 = np.log(k), k**3 * pk / (2 * np.pi**2)
    sigma2 = np.trapezoid(delta2 * np.exp(-(k[None, :] * R[:, None])**2), lnk, axis=-1)      # decreasing with R
    if sigma2[0] < 1.0:
        return np.nan, np.nan
    if sigma2[-1] > 1.0:
        raise ValueError("sigma(R) > 1 at the largest R: extend R")
    r_sigma = np.exp(np.interp(0.0, np.log(sigma2[::-1]), np.log(R[::-1])))
    x2 = (k * r_sigma)**2
    return r_sigma, -3.0 + np.trapezoid(delta2 * 2 * x2 * np.exp(-x2), lnk) / np.trapezoid(delta2 * np.exp(-x2), lnk)


def top_hat_sigma(k, pk, R):
    """sigma(R) for a spherical top-hat filter.

    Parameters
    ----------
    k : array
        Wavenumbers, in 1/Mpc.
    pk : array
        Linear P(k), in Mpc^3.
    R : float
        Radius, in Mpc.

    Returns
    -------
    float
        sigma(R).
    """
    x = k * R
    W = 3 * (np.sin(x) - x * np.cos(x)) / x**3
    return np.sqrt(np.trapezoid(k**3 * pk / (2 * np.pi**2) * W**2, np.log(k)))
