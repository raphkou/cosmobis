"""CovarianceTerm interface; the covariance is the sum of its terms."""


class CovarianceTerm:
    """One term of the covariance of a DataVector. Subclasses define __call__."""

    def __call__(self, datavector, cls, survey):
        """Covariance matrix of the data vector for this term.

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
            Covariance matrix, in data-vector order.
        """
        raise NotImplementedError
