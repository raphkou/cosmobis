"""Backends giving P(k, z), chi(z), H(z) and D(z): CCL (CAMB transfer by default), CAMB, tabulated.

Units: k in 1/Mpc, P in Mpc^3, chi in Mpc, H = H(z)/c in 1/Mpc, D(z) normalised to 1 at z = 0.
"""
import numpy as np
from scipy.interpolate import CubicSpline, RegularGridInterpolator

C_KM_S = 299792.458


class Backend:
    """Interface of the cosmology backends. Subclasses define the four methods below, Omega_m and n_s (n_s is only
    needed by matter.BiHalofit)."""

    Omega_m = None
    n_s = None

    def pk(self, k, z, nonlinear=False):
        """Matter power spectrum.

        Parameters
        ----------
        k : array
            Wavenumbers in 1/Mpc.
        z : float
            Redshift.
        nonlinear : bool
            Non-linear instead of linear power spectrum.

        Returns
        -------
        array
            P(k, z) in Mpc^3, shape of k.
        """
        raise NotImplementedError

    def chi(self, z):
        """Comoving distance in Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            chi(z) in Mpc.
        """
        raise NotImplementedError

    def H(self, z):
        """Hubble rate H(z)/c in 1/Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            H(z)/c in 1/Mpc.
        """
        raise NotImplementedError

    def growth(self, z):
        """Linear growth factor D(z), with D(0) = 1.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            D(z).
        """
        raise NotImplementedError


class CCLBackend(Backend):
    """CCL, with CAMB as Boltzmann code.

    Parameters
    ----------
    cosmology : Cosmology
        Cosmological parameters.
    transfer_function : str
        CCL transfer function; 'boltzmann_camb' or 'boltzmann_class'.
    halofit_version : str
        CAMB non-linear model used for the non-linear power spectrum.
    extra_camb_params : dict, optional
        Other CAMB settings passed through CCL, e.g. {"HMCode_logT_AGN": 7.7} with 'mead2020_feedback'.
    """

    def __init__(self, cosmology, transfer_function="boltzmann_camb", halofit_version="mead2020",
                 extra_camb_params=None):
        import pyccl as ccl
        self._ccl = ccl
        c = cosmology
        self.cosmo = ccl.Cosmology(Omega_c=c.Omega_c, Omega_b=c.Omega_b, h=c.h, n_s=c.n_s, A_s=c.A_s,
                                   m_nu=c.m_nu, w0=c.w0, wa=c.wa, Neff=c.Neff, mass_split="single",
                                   transfer_function=transfer_function, matter_power_spectrum="camb",
                                   extra_parameters={"camb": {"halofit_version": halofit_version,
                                                              "dark_energy_model": "ppf",
                                                              **(extra_camb_params or {})}})
        self.Omega_m = self.cosmo["Omega_m"]
        self.h, self.n_s = c.h, c.n_s

    def pk(self, k, z, nonlinear=False):
        """Matter power spectrum in Mpc^3.

        Parameters
        ----------
        k : array
            Wavenumbers in 1/Mpc.
        z : float
            Redshift.
        nonlinear : bool
            Non-linear instead of linear power spectrum.

        Returns
        -------
        array
            P(k, z) in Mpc^3, shape of k.
        """
        f = self._ccl.nonlin_matter_power if nonlinear else self._ccl.linear_matter_power
        return f(self.cosmo, np.asarray(k, dtype=float), 1.0 / (1.0 + z))

    def chi(self, z):
        """Comoving distance in Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            chi(z) in Mpc.
        """
        return self._ccl.comoving_radial_distance(self.cosmo, 1.0 / (1.0 + np.asarray(z, dtype=float)))

    def H(self, z):
        """Hubble rate H(z)/c in 1/Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            H(z)/c in 1/Mpc.
        """
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return self._ccl.h_over_h0(self.cosmo, a) * 100.0 * self.h / C_KM_S

    def growth(self, z):
        """Linear growth factor D(z), with D(0) = 1.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            D(z).
        """
        return self._ccl.growth_factor(self.cosmo, 1.0 / (1.0 + np.asarray(z, dtype=float)))


class CAMBBackend(Backend):
    """CAMB, called directly.

    Parameters
    ----------
    cosmology : Cosmology
        Cosmological parameters.
    zmax : float
        Largest redshift of the power spectrum tables.
    kmax : float
        Largest wavenumber of the power spectrum tables, in 1/Mpc.
    halofit_version : str
        CAMB non-linear model used for the non-linear power spectrum.
    extra_camb_params : dict, optional
        Other arguments of camb.set_params, e.g. {"HMCode_logT_AGN": 7.7} with 'mead2020_feedback'.
    """

    def __init__(self, cosmology, zmax=5.0, kmax=10.0, halofit_version="mead2020", extra_camb_params=None):
        import camb
        c = cosmology
        pars = camb.set_params(H0=100 * c.h, ombh2=c.Omega_b * c.h**2, omch2=c.Omega_c * c.h**2, As=c.A_s,
                               ns=c.n_s, mnu=c.m_nu, nnu=c.Neff, w=c.w0, wa=c.wa, dark_energy_model="ppf",
                               NonLinear="NonLinear_both", halofit_version=halofit_version,
                               **(extra_camb_params or {}))
        pars.set_matter_power(redshifts=np.linspace(0.0, zmax, 150)[::-1], kmax=kmax)
        self.results = camb.get_results(pars)
        self._pk = {nl: camb.get_matter_power_interpolator(pars, nonlinear=nl, hubble_units=False, k_hunit=False,
                                                           zmax=zmax, kmax=kmax).P
                    for nl in (False, True)}
        self.Omega_m = sum(self.results.get_Omega(s, z=0) for s in ("cdm", "baryon", "nu"))
        self.n_s = c.n_s

    def pk(self, k, z, nonlinear=False):
        """Matter power spectrum in Mpc^3.

        Parameters
        ----------
        k : array
            Wavenumbers in 1/Mpc.
        z : float
            Redshift.
        nonlinear : bool
            Non-linear instead of linear power spectrum.

        Returns
        -------
        array
            P(k, z) in Mpc^3, shape of k.
        """
        return self._pk[nonlinear](z, np.asarray(k, dtype=float))

    def chi(self, z):
        """Comoving distance in Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            chi(z) in Mpc, shape of z.
        """
        z = np.asarray(z, dtype=float)
        return np.asarray(self.results.comoving_radial_distance(np.atleast_1d(z))).reshape(z.shape)

    def H(self, z):
        """Hubble rate H(z)/c in 1/Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            H(z)/c in 1/Mpc, shape of z.
        """
        z = np.asarray(z, dtype=float)
        return np.asarray(self.results.h_of_z(np.atleast_1d(z))).reshape(z.shape)

    def growth(self, z):
        """Linear growth factor D(z), with D(0) = 1.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            D(z), shape (len(z),).
        """
        # scale-dependent with massive neutrinos: taken at k = 0.1 / Mpc
        z = np.atleast_1d(np.asarray(z, dtype=float))
        pk = self._pk[False](z, np.array([0.1])).reshape(len(z))
        return np.sqrt(pk / self._pk[False](0.0, np.array([0.1])).ravel()[0])


class TabulatedBackend(Backend):
    """Backend built from tables given by the user.

    Parameters
    ----------
    k : array
        Wavenumbers of the power spectrum tables, in 1/Mpc, increasing.
    z : array
        Redshifts of all tables, increasing.
    pk_lin : array, shape (len(z), len(k))
        Linear matter power spectrum in Mpc^3.
    chi : array
        Comoving distance at z, in Mpc.
    H : array
        H(z)/c at z, in 1/Mpc.
    growth : array
        Linear growth factor at z, with D(0) = 1.
    Omega_m : float
        Total matter density today.
    pk_nl : array, shape (len(z), len(k)), optional
        Non-linear matter power spectrum in Mpc^3.
    n_s : float, optional
        Scalar spectral index (needed by matter.BiHalofit).
    """

    def __init__(self, k, z, pk_lin, chi, H, growth, Omega_m, pk_nl=None, n_s=None):
        logk = np.log(k)
        self._pk = {False: RegularGridInterpolator((z, logk), np.log(pk_lin), bounds_error=False, fill_value=None)}
        if pk_nl is not None:
            self._pk[True] = RegularGridInterpolator((z, logk), np.log(pk_nl), bounds_error=False, fill_value=None)
        self._chi, self._H, self._D = CubicSpline(z, chi), CubicSpline(z, H), CubicSpline(z, growth)
        self.Omega_m, self.n_s = Omega_m, n_s

    def pk(self, k, z, nonlinear=False):
        """Matter power spectrum in Mpc^3.

        Parameters
        ----------
        k : array
            Wavenumbers in 1/Mpc.
        z : float
            Redshift.
        nonlinear : bool
            Non-linear instead of linear power spectrum.

        Returns
        -------
        array
            P(k, z) in Mpc^3, shape of k.
        """
        k = np.asarray(k, dtype=float)
        pts = np.stack([np.full(k.shape, z), np.log(k)], axis=-1)
        return np.exp(self._pk[nonlinear](pts))

    def chi(self, z):
        """Comoving distance in Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            chi(z) in Mpc.
        """
        return self._chi(z)

    def H(self, z):
        """Hubble rate H(z)/c in 1/Mpc.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            H(z)/c in 1/Mpc.
        """
        return self._H(z)

    def growth(self, z):
        """Linear growth factor D(z), with D(0) = 1.

        Parameters
        ----------
        z : array
            Redshifts.

        Returns
        -------
        array
            D(z).
        """
        return self._D(z)
