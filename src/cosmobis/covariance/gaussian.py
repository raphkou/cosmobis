"""Gaussian covariance term of a DataVector."""
import numpy as np
from scipy.linalg import block_diag

from .base import CovarianceTerm
from .gaussian_2pt import gaussian_2pt
from .gaussian_3pt import gaussian_3pt
from .gaussian_skew import gaussian_skew


class Gaussian(CovarianceTerm):
    """Gaussian covariance of each block type. Blocks of different types (power spectra, bispectra, skew spectra)
    are taken as uncorrelated: the Gaussian bispectrum x skew spectrum covariance is not included yet."""

    def __call__(self, datavector, cls, survey):
        """Block-diagonal Gaussian covariance of the data vector.

        Parameters
        ----------
        datavector : DataVector
            Data vector, in its order.
        cls : Cls
            Signal power spectra.
        survey : Survey
            Sky fraction and noise.

        Returns
        -------
        array, shape (n, n)
            Covariance matrix, in data-vector order; blocks of different statistics are zero.
        """
        mats = []
        for kind, items in datavector.groups():
            if kind == "cl":
                mats.append(gaussian_2pt(items, cls, survey))
            elif kind == "bk":
                mats.append(gaussian_3pt(items, cls, survey))
            else:
                mats.append(gaussian_skew(items, cls, survey))
        return block_diag(*mats) if mats else np.zeros((0, 0))
