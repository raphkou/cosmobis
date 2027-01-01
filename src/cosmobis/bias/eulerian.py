"""Eulerian bias: delta_g = b1 delta + b2/2 delta^2 + bs2/2 s^2 (CCL convention)."""
from dataclasses import dataclass, field, replace

import numpy as np

from .base import BiasModel


@dataclass(frozen=True)
class Eulerian(BiasModel):
    """Second-order Eulerian bias with constant coefficients.

    Parameters
    ----------
    b1 : float
        Linear bias.
    b2 : float
        Quadratic bias.
    bs2 : float
        Tidal bias; replaced by its relation if relations has one.
    b3nl, bk2 : float
        Third-order non-local and k^2 biases; they enter the 1-loop power spectra only.
    relations : dict, optional
        {name: function(parameters) -> value}, e.g. relations.coevolution.
    """
    b1: float
    b2: float = 0.0
    bs2: float = 0.0
    b3nl: float = 0.0
    bk2: float = 0.0
    relations: dict = field(default_factory=dict)

    @property
    def values(self):
        """Parameters after the relations are applied."""
        p = {"b1": self.b1, "b2": self.b2, "bs2": self.bs2, "b3nl": self.b3nl, "bk2": self.bk2}
        p.update({name: f(p) for name, f in self.relations.items()})
        return p

    def replace(self, **changes):
        """Copy with some parameters changed.

        Parameters
        ----------
        **changes : float
            New values of the parameters, by name.

        Returns
        -------
        Eulerian
            New bias model.
        """
        return replace(self, **changes)

    def linear(self, z):
        """Linear bias b1 at each redshift.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            b1 on z.
        """
        return np.full(len(z), self.values["b1"], dtype=float)

    def quadratic(self, z):
        """List of (angular term name, factor): F2 with b1, delta2 with b2/2, s2 with bs2/2.

        Parameters
        ----------
        z : array
            Redshifts (the coefficients are constant).

        Returns
        -------
        list of (str, float)
            [('F2', b1), ('delta2', b2 / 2), ('s2', bs2 / 2)].
        """
        p = self.values
        return [("F2", p["b1"]), ("delta2", 0.5 * p["b2"]), ("s2", 0.5 * p["bs2"])]
