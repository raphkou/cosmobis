"""Covariance matrices, as sums of CovarianceTerm objects."""
from .base import CovarianceTerm
from .gaussian import Gaussian
from .gaussian_2pt import gaussian_2pt
from .gaussian_3pt import gaussian_3pt
from .gaussian_skew import gaussian_skew


def covariance(datavector, cls, survey, terms=None):
    """Covariance of a data vector: sum of its terms (default: Gaussian only).

    Parameters
    ----------
    datavector : DataVector
        Data vector.
    cls : Cls
        Signal power spectra.
    survey : Survey
        Sky fraction and noise.
    terms : list of CovarianceTerm, optional
        Terms to add up.

    Returns
    -------
    array, shape (n, n)
        Covariance matrix, in data-vector order.
    """
    return sum(term(datavector, cls, survey) for term in (terms or [Gaussian()]))
