"""ShotNoise, ShapeNoise and Survey (f_sky, noise of each tracer)."""
from dataclasses import dataclass, field

import numpy as np

ARCMIN2_PER_SR = (180.0 * 60.0 / np.pi)**2


@dataclass(frozen=True)
class ShotNoise:
    """Poisson noise 1 / n of galaxy counts.

    Parameters
    ----------
    n_arcmin2 : float
        Number density in arcmin^-2.
    """
    n_arcmin2: float

    @property
    def value(self):
        """Noise power spectrum 1 / n, n in sr^-1."""
        return 1.0 / (self.n_arcmin2 * ARCMIN2_PER_SR)


@dataclass(frozen=True)
class ShapeNoise:
    """Shape noise sigma_e^2 / n of shear.

    Parameters
    ----------
    sigma_e : float
        Ellipticity dispersion per component.
    n_arcmin2 : float
        Effective number density in arcmin^-2.
    """
    sigma_e: float
    n_arcmin2: float

    @property
    def value(self):
        """Noise power spectrum sigma_e^2 / n, n in sr^-1."""
        return self.sigma_e**2 / (self.n_arcmin2 * ARCMIN2_PER_SR)


@dataclass(frozen=True)
class Survey:
    """Sky fraction and noise of each tracer.

    Parameters
    ----------
    f_sky : float
        Observed fraction of the sky.
    noise : dict
        {tracer name: ShotNoise or ShapeNoise}; tracers not listed have no noise.
    """
    f_sky: float
    noise: dict = field(default_factory=dict)

    def total(self, cls, a, b, ells):
        """Signal + noise C_l of the pair (a, b).

        Parameters
        ----------
        cls : Cls
            Signal power spectra.
        a, b : str
            Names of the tracers.
        ells : array of int
            Multipoles.

        Returns
        -------
        array
            C_l, plus the noise if a == b.
        """
        cl = cls(a, b, ells)
        return cl + self.noise[a].value if a == b and a in self.noise else cl
