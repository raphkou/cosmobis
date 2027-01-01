"""Model: cosmology backend and matter bispectrum, with the Limber tables they give on a redshift grid."""
import numpy as np

from .matter import TreeLevel
from .tracers.base import trapz_weights


class Model:
    """Everything that is not a tracer.

    Parameters
    ----------
    backend : Backend
        Cosmology backend.
    matter : MatterBispectrum
        Matter bispectrum model.
    """

    def __init__(self, backend, matter=None):
        self.backend = backend
        self.matter = TreeLevel() if matter is None else matter
        self._cache = {}

    def limber(self, z, lmax):
        """Limber tables on z: chi, z-weights H^2 / chi^4 dz and P[(l + 1/2) / chi(z), z] for l <= lmax.

        Parameters
        ----------
        z : array
            Redshift grid.
        lmax : int
            Largest multipole.

        Returns
        -------
        dict
            'chi' (on z, Mpc), 'weight' (on z) and 'pk' (array (lmax' + 1, Nz), lmax' >= lmax, Mpc^3).
        """
        key = hash(np.asarray(z, dtype=float).tobytes())
        if key not in self._cache or self._cache[key]["pk"].shape[0] <= lmax:
            chi, H = self.backend.chi(z), self.backend.H(z)
            ells = np.arange(lmax + 1)
            pk = np.empty((lmax + 1, len(z)))
            for i in range(len(z)):
                pk[:, i] = self.backend.pk((ells + 0.5) / chi[i], z[i], nonlinear=self.matter.nonlinear_pk)
            self._cache[key] = {"chi": chi, "weight": trapz_weights(z) * H**2 / chi**4, "pk": pk}
        return self._cache[key]
