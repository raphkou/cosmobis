"""NumberCounts: galaxy clustering with a bias model, linear magnification and photo-z shift and stretch."""
from dataclasses import dataclass, replace

import numpy as np

from .base import Field, Tracer, normalised_nz
from .shear import lensing_window


@dataclass(frozen=True, eq=False)
class NumberCounts(Tracer):
    """Galaxy number counts, delta_obs = delta_g + (5 s - 2) kappa, with kappa the convergence of sources
    distributed as the n(z) of the tracer (linear magnification; terms of second order neglected).

    Parameters
    ----------
    z : array
        Redshift grid, shared by all tracers.
    nz : array
        Redshift distribution on z (any normalisation).
    bias : BiasModel
        Galaxy bias.
    dz : float
        Photo-z shift of the mean, <z> -> <z> + dz.
    stretch : float
        Photo-z stretch of the width around the mean (1 for none).
    s_mag : float or array or None
        Magnification bias slope s = dlog10 N(<m) / dm at the magnitude limit, constant or on z; None for no
        magnification (s = 0.4 gives none either).
    name : str
        Label of the tracer.
    """
    z: np.ndarray
    nz: np.ndarray
    bias: object
    dz: float = 0.0
    stretch: float = 1.0
    s_mag: object = None
    name: str = "g"

    def replace(self, **changes):
        """Copy with some attributes changed.

        Parameters
        ----------
        **changes : object
            New values, by attribute name.

        Returns
        -------
        NumberCounts
            New tracer.
        """
        return replace(self, **changes)

    def nz_normalised(self):
        """Normalised n(z) after the photo-z shift and stretch.

        Returns
        -------
        array
            n(z) on self.z.
        """
        return normalised_nz(self.z, self.nz, self.dz, self.stretch)

    def magnification_window(self, backend):
        """(5 s - 2) times the lensing efficiency of the n(z), per unit redshift; s may depend on z.

        Parameters
        ----------
        backend : Backend
            Cosmology backend.

        Returns
        -------
        array
            Window on self.z.
        """
        factor = 5.0 * np.broadcast_to(np.asarray(self.s_mag, dtype=float), self.z.shape) - 2.0
        return lensing_window(self.z, factor * self.nz_normalised(), backend)

    def fields(self, model):
        """Clustering field, plus the magnification field if s_mag is set.

        Parameters
        ----------
        model : Model
            Cosmology backend and matter model.

        Returns
        -------
        list of Field
            Clustering field, and magnification field if any.
        """
        out = [Field(self.nz_normalised(), self.bias.linear(self.z), self.bias.quadratic(self.z))]
        if self.s_mag is not None:
            ones = np.ones(len(self.z))
            out.append(Field(self.magnification_window(model.backend), ones, [("F2", ones)]))
        return out
