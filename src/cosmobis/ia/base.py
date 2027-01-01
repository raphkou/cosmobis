"""IAModel interface."""


class IAModel:
    """Intrinsic alignment field at tree level: linear kernel and quadratic kernel terms."""

    def kernels(self, z, backend):
        """Linear kernel and list of (angular term name, factor) of the quadratic kernel.

        Parameters
        ----------
        z : array
            Redshifts.
        backend : Backend
            Cosmology backend (growth factor, Omega_m).

        Returns
        -------
        linear : array
            Linear kernel on z.
        quadratic : list of (str, array)
            Angular term name and its factor on z.
        """
        raise NotImplementedError
