"""Shear: weak lensing with an IA model, multiplicative bias m and photo-z shift and stretch."""
from dataclasses import dataclass, replace

import numpy as np

from .base import Field, Tracer, normalised_nz


def lensing_window(z, nz, backend, n_sub=200):
    """Lensing efficiency per unit redshift,
    W(z) = 3/2 Omega_m H0^2 (1 + z) / H(z) chi(z) int_z^zmax dz' n(z') (1 - chi(z) / chi(z')).

    Parameters
    ----------
    z : array
        Redshift grid.
    nz : array
        Normalised redshift distribution on z.
    backend : Backend
        Cosmology backend.
    n_sub : int
        Points of the z' integral for each z.

    Returns
    -------
    array
        W(z) on z.
    """
    zp = np.linspace(z, z[-1] + 1e-3, n_sub)                       # (n_sub, Nz)
    chi, chip = backend.chi(z), backend.chi(zp.ravel()).reshape(zp.shape)
    integrand = np.interp(zp, z, nz) * (1.0 - chi / chip)
    integral = np.trapezoid(integrand, zp, axis=0)
    return 1.5 * backend.Omega_m * backend.H(0.0)**2 * (1.0 + z) / backend.H(z) * chi * integral


@dataclass(frozen=True, eq=False)
class Shear(Tracer):
    """Cosmic shear, including intrinsic alignments.

    Parameters
    ----------
    z : array
        Redshift grid, shared by all tracers.
    nz : array
        Redshift distribution on z (any normalisation).
    ia : IAModel or None
        Intrinsic alignment model; None for no IA.
    m : float
        Multiplicative shear bias.
    dz : float
        Photo-z shift of the mean, <z> -> <z> + dz.
    stretch : float
        Photo-z stretch of the width around the mean (1 for none).
    name : str
        Label of the tracer.
    """
    z: np.ndarray
    nz: np.ndarray
    ia: object = None
    m: float = 0.0
    dz: float = 0.0
    stretch: float = 1.0
    name: str = "s"

    def replace(self, **changes):
        """Copy with some attributes changed.

        Parameters
        ----------
        **changes : object
            New values, by attribute name.

        Returns
        -------
        Shear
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

    def fields(self, model):
        """Lensing field, plus the IA field if ia is set; both scaled by 1 + m.

        Parameters
        ----------
        model : Model
            Cosmology backend and matter model.

        Returns
        -------
        list of Field
            Lensing field, and IA field if any.
        """
        nz = self.nz_normalised()
        ones = np.ones(len(self.z))
        out = [Field(lensing_window(self.z, nz, model.backend), ones, [("F2", ones)], 1.0 + self.m)]
        if self.ia is not None:
            linear, quadratic = self.ia.kernels(self.z, model.backend)
            out.append(Field(nz, linear, quadratic, 1.0 + self.m))
        return out
