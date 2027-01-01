"""Tracer interface and the Field it is made of."""
from dataclasses import dataclass

import numpy as np


def trapz_weights(z):
    """Weights w such that sum(w * f) is the trapezoidal integral of f over z.

    Parameters
    ----------
    z : array
        Integration grid.

    Returns
    -------
    array
        Weights on z.
    """
    w = np.zeros(len(z))
    dz = np.diff(z)
    w[:-1] += 0.5 * dz
    w[1:] += 0.5 * dz
    return w


def shift_nz(z, nz, dz):
    """n(z) shifted by dz: n(z - dz), zero outside the grid.

    Parameters
    ----------
    z : array
        Redshift grid.
    nz : array
        Redshift distribution on z.
    dz : float
        Shift.

    Returns
    -------
    array
        Shifted n(z).
    """
    return np.interp(z - dz, z, nz, left=0.0, right=0.0)


def shift_stretch_nz(z, nz, dz=0.0, stretch=1.0):
    """n(z) shifted by dz and stretched by stretch around its mean <z>: n(<z> + (z - <z> - dz) / stretch) / stretch,
    zero outside the grid. The mean becomes <z> + dz and the width is multiplied by stretch.

    Parameters
    ----------
    z : array
        Redshift grid.
    nz : array
        Redshift distribution on z.
    dz : float
        Shift.
    stretch : float
        Stretch factor (1 for none).

    Returns
    -------
    array
        Shifted and stretched n(z).
    """
    if stretch == 1.0:
        return shift_nz(z, nz, dz)
    w = trapz_weights(z) * nz
    mean = np.sum(w * z) / np.sum(w)
    return np.interp(mean + (z - mean - dz) / stretch, z, nz, left=0.0, right=0.0) / stretch


def normalised_nz(z, nz, dz=0.0, stretch=1.0):
    """n(z) shifted and stretched (shift_stretch_nz), normalised with the trapezoidal rule on z.

    Parameters
    ----------
    z : array
        Redshift grid.
    nz : array
        Redshift distribution on z.
    dz : float
        Shift.
    stretch : float
        Stretch factor (1 for none).

    Returns
    -------
    array
        Normalised n(z).
    """
    nz = shift_stretch_nz(z, nz, dz, stretch)
    return nz / np.sum(trapz_weights(z) * nz)


@dataclass(frozen=True, eq=False)
class Field:
    """One component of a tracer, on the tracer's redshift grid.

    Parameters
    ----------
    window : array
        Radial kernel W(z), per unit redshift.
    linear : array
        Linear kernel L(z).
    quadratic : list
        (angular term name, factor(z)) of the quadratic kernel.
    amplitude : float
        Overall factor, e.g. 1 + m for shear.
    """
    window: np.ndarray
    linear: np.ndarray
    quadratic: list
    amplitude: float = 1.0


class Tracer:
    """A projected field: a sum of Fields. Subclasses define z, name and fields()."""

    def fields(self, model):
        """Fields of the tracer.

        Parameters
        ----------
        model : Model
            Cosmology backend and matter model.

        Returns
        -------
        list of Field
            Fields of the tracer.
        """
        raise NotImplementedError
