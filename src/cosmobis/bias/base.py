"""BiasModel interface."""


class BiasModel:
    """Galaxy bias at tree level: linear kernel and quadratic kernel terms.

    The quadratic kernel of the galaxy field at its quadratic leg is sum_r angular_r * factor_r(z),
    with angular_r one of the terms of kernels.Leg ('F2', 'delta2', 's2', ...).
    """

    def linear(self, z):
        """Linear bias.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            b1(z).
        """
        raise NotImplementedError

    def quadratic(self, z):
        """List of (angular term name, factor) of the quadratic kernel.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        list of (str, array)
            Angular term name and its factor on z.
        """
        raise NotImplementedError
