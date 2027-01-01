"""Tree-level matter bispectrum (F2), with linear or non-linear P(k)."""
from ..kernels import cosine, f2
from .base import MatterBispectrum


class TreeLevel(MatterBispectrum):
    """Tree-level bispectrum.

    Parameters
    ----------
    pk : str
        'linear' (tree level) or 'nonlinear' (effective tree level with the non-linear P(k)).
    """

    def __init__(self, pk="linear"):
        if pk not in ("linear", "nonlinear"):
            raise ValueError(f"pk must be 'linear' or 'nonlinear', not {pk!r}")
        self.pk = pk
        self.nonlinear_pk = pk == "nonlinear"


def f2_cyclic(k1, k2, k3):
    """F2(k1, k2), F2(k2, k3), F2(k3, k1) of a closed triangle (kernels.f2).

    Parameters
    ----------
    k1, k2, k3 : array
        Lengths of the three wavevectors (or of l + 1/2).

    Returns
    -------
    F12, F23, F31 : array
        The three kernels.
    """
    return (f2(k1, k2, cosine(k3, k1, k2)), f2(k2, k3, cosine(k1, k2, k3)), f2(k3, k1, cosine(k2, k3, k1)))


def tree_bispectrum(k1, k2, k3, P1, P2, P3, F=None):
    """Tree-level matter bispectrum 2 [F2(k1, k2) P1 P2 + 2 cyclic].

    Parameters
    ----------
    k1, k2, k3 : array
        Wavenumbers.
    P1, P2, P3 : array
        P at k1, k2, k3.
    F : tuple of 3 array, optional
        f2_cyclic(k1, k2, k3), if already computed.

    Returns
    -------
    array
        B_tree, in the units of P^2.
    """
    F12, F23, F31 = f2_cyclic(k1, k2, k3) if F is None else F
    return 2 * (F12 * P1 * P2 + F23 * P2 * P3 + F31 * P3 * P1)
