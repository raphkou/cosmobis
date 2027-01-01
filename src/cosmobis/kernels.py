"""Angular terms of the tree-level quadratic kernels, for the Limber wavenumbers k = (l + 1/2) / chi.
For the quadratic leg c, a and b are the linear legs and mu_ab the cosine between k_a and k_b (k_a + k_b + k_c = 0).
"""
from functools import cached_property

import numpy as np

# Legs (a, b, c) when leg 0, 1 or 2 is the quadratic one
LEG_ORDER = ((1, 2, 0), (0, 2, 1), (0, 1, 2))


def f2(la, lb, mu):
    """Standard perturbation theory kernel F2.

    Parameters
    ----------
    la, lb : array
        Lengths of the two linear legs.
    mu : array
        Cosine of the angle between them.

    Returns
    -------
    array
        F2.
    """
    return 5.0 / 7.0 + 0.5 * (la / lb + lb / la) * mu + 2.0 / 7.0 * mu**2


def cosine(l_opposite, l1, l2):
    """Cosine between the legs l1 and l2 of a closed triangle.

    Parameters
    ----------
    l_opposite : array
        Length of the third leg.
    l1, l2 : array
        Lengths of the two legs.

    Returns
    -------
    array
        Cosine.
    """
    return (l_opposite**2 - l1**2 - l2**2) / (2.0 * l1 * l2)


class Leg:
    """Triangle seen from its quadratic leg.

    Parameters
    ----------
    l1, l2, l3 : array of int
        Multipoles of the triplets.
    position : int
        Quadratic leg: 0, 1 or 2.
    """

    def __init__(self, l1, l2, l3, position):
        ls = (np.asarray(l1) + 0.5, np.asarray(l2) + 0.5, np.asarray(l3) + 0.5)
        a, b, c = LEG_ORDER[position]
        self.la, self.lb, self.lc = ls[a], ls[b], ls[c]

    @cached_property
    def mu_ab(self):
        """Cosine between the linear legs a and b."""
        return cosine(self.lc, self.la, self.lb)

    @cached_property
    def F2(self):
        """F2 kernel of the linear legs a and b."""
        return f2(self.la, self.lb, self.mu_ab)

    @cached_property
    def delta2(self):
        """Term of the b2 bias: 1."""
        return np.ones_like(self.la)

    @cached_property
    def s2(self):
        """Tidal term mu_ab^2 - 1/3."""
        return self.mu_ab**2 - 1.0 / 3.0

    @cached_property
    def tatt_t(self):
        """TATT tidal torquing term mu_ac^2 + mu_bc^2 - 1."""
        # mu_ac^2 + mu_bc^2 - 1; with U = T for a closed triangle, the TATT kernel needs only this term
        return cosine(self.lb, self.la, self.lc)**2 + cosine(self.la, self.lb, self.lc)**2 - 1.0

    def term(self, name):
        """Angular term by name: 'F2', 'delta2', 's2' or 'tatt_t'.

        Parameters
        ----------
        name : str
            Name of the term.

        Returns
        -------
        array
            Values of the term on the triplets.
        """
        return getattr(self, name)
