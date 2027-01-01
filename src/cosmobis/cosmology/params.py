"""Cosmology: plain container of the cosmological parameters."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Cosmology:
    """Flat w0waCDM cosmology with massive neutrinos.

    Parameters
    ----------
    Omega_c : float
        Cold dark matter density today.
    Omega_b : float
        Baryon density today.
    h : float
        H0 / (100 km/s/Mpc).
    n_s : float
        Scalar spectral index.
    A_s : float
        Amplitude of the primordial power spectrum at k = 0.05 / Mpc.
    m_nu : float
        Sum of the neutrino masses in eV, carried by one massive neutrino.
    w0, wa : float
        Dark energy equation of state w(a) = w0 + wa (1 - a).
    Neff : float
        Effective number of relativistic species.
    """
    Omega_c: float
    Omega_b: float
    h: float
    n_s: float
    A_s: float
    m_nu: float = 0.06
    w0: float = -1.0
    wa: float = 0.0
    Neff: float = 3.046

    def replace(self, **changes):
        """Copy with some parameters changed.

        Parameters
        ----------
        **changes : float
            New values of the parameters, by name.

        Returns
        -------
        Cosmology
            New parameters.
        """
        return replace(self, **changes)
