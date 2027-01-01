"""Tidal alignment and tidal torquing (TATT) model; NLA is A2 = Adelta = 0."""
from dataclasses import dataclass, replace

from .base import IAModel

C1_RHO_CRIT = 0.0134


@dataclass(frozen=True)
class TATT(IAModel):
    """TATT amplitudes C1 = -A1 c(z)^eta1 C Omega_m / D, C2 = 5 A2 c(z)^eta2 C Omega_m / D^2, C1delta = Adelta C1,
    with c(z) = (1 + z) / (1 + z_piv) and C = 0.0134.

    Parameters
    ----------
    A1, A2, Adelta : float
        Amplitudes of the tidal alignment, tidal torquing and density weighting terms.
    eta1, eta2 : float
        Redshift slopes of A1 and A2.
    z_piv : float
        Pivot redshift.
    """
    A1: float
    A2: float = 0.0
    Adelta: float = 0.0
    eta1: float = 0.0
    eta2: float = 0.0
    z_piv: float = 0.62

    def replace(self, **changes):
        """Copy with some parameters changed.

        Parameters
        ----------
        **changes : float
            New values of the parameters, by name.

        Returns
        -------
        TATT
            New IA model.
        """
        return replace(self, **changes)

    def amplitudes(self, z, backend):
        """C1, C2 and C1delta at z.

        Parameters
        ----------
        z : array
            Redshifts.
        backend : Backend
            Cosmology backend (growth factor, Omega_m).

        Returns
        -------
        C1, C2, C1delta : array
            Amplitudes on z.
        """
        D = backend.growth(z)
        c = (1.0 + z) / (1.0 + self.z_piv)
        C1 = -self.A1 * c**self.eta1 * C1_RHO_CRIT * backend.Omega_m / D
        C2 = 5.0 * self.A2 * c**self.eta2 * C1_RHO_CRIT * backend.Omega_m / D**2
        return C1, C2, self.Adelta * C1

    def kernels(self, z, backend):
        """Linear kernel C1 and quadratic kernel terms [('F2', C1), ('tatt_t', C1delta + C2/3)].

        Parameters
        ----------
        z : array
            Redshifts.
        backend : Backend
            Cosmology backend (growth factor, Omega_m).

        Returns
        -------
        linear : array
            C1 on z.
        quadratic : list of (str, array)
            [('F2', C1), ('tatt_t', C1delta + C2 / 3)].
        """
        # Quadratic kernel C1 F2 + (C1delta - 2/3 C2) T + C2 U, with U = T for a closed triangle
        C1, C2, C1delta = self.amplitudes(z, backend)
        return C1, [("F2", C1), ("tatt_t", C1delta + C2 / 3.0)]
