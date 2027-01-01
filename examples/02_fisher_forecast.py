"""Fisher forecast with power spectra, bispectra and skew spectra of 1 lens bin and 2 source bins (synthetic n(z)).
Needs the 'pt' extra (C_l from CCL); prints the marginalised errors without and with the 3pt statistics (~2.5 min).
"""
import numpy as np

import cosmobis as cb

z = np.linspace(1e-3, 3.0, 250)
lmin, lmax = 20, 300
f_sky = 0.3
f = cb.GaussianFilter.from_fwhm_arcmin(15.0)

fiducial = {"Omega_c": 0.265, "A_s": 2.1, "b1": 1.6, "A1": 0.5}    # A_s in units of 1e-9
steps = {"Omega_c": 0.005, "A_s": 0.03, "b1": 0.05, "A1": 0.1}
survey = cb.Survey(f_sky=f_sky, noise={"g0": cb.ShotNoise(0.3), "s0": cb.ShapeNoise(0.26, 5.0),
                                       "s1": cb.ShapeNoise(0.26, 5.0)})


def setup(p):
    """Model, tracers and data vector for the parameters p.

    Parameters
    ----------
    p : dict
        Values of the parameters, by name (keys of fiducial).

    Returns
    -------
    model : Model
        Cosmology backend and matter bispectrum.
    cls : Cls
        Power spectra predicted by CCL.
    dv : DataVector
        Data vector (not computed yet).
    """
    cosmo = cb.Cosmology(Omega_c=p["Omega_c"], Omega_b=0.049, h=0.674, n_s=0.965, A_s=p["A_s"] * 1e-9)
    model = cb.Model(cb.CCLBackend(cosmo))
    g0 = cb.NumberCounts(z, np.exp(-0.5 * ((z - 0.5) / 0.08)**2),
                         cb.bias.Eulerian(b1=p["b1"], relations=cb.bias.coevolution), name="g0")
    ia = cb.ia.TATT(A1=p["A1"])
    s0 = cb.Shear(z, np.exp(-0.5 * ((z - 0.7) / 0.3)**2), ia=ia, name="s0")
    s1 = cb.Shear(z, np.exp(-0.5 * ((z - 1.2) / 0.3)**2), ia=ia, name="s1")
    tracers = [g0, s0, s1]
    dv = cb.DataVector()
    dv.add_cls([(g0, g0), (g0, s0), (g0, s1), (s0, s0), (s0, s1), (s1, s1)], cb.EllBinning.linear(lmin, lmax, 20))
    dv.add_bispectra([(g0, g0, g0), (g0, g0, s1), (g0, s1, s1), (s0, s1, s1), (s1, s1, s1)],
                     cb.EllBinning.linear(lmin, lmax, 40))
    dv.add_skew_spectra([(g0, g0, g0), (s1, s1, s1)], cb.EllBinning.linear(lmin, lmax, 20), lmin, lmax, (f, f, None))
    cls = cb.cls.predict_ccl(model.backend, tracers, np.arange(2, lmax + 1))
    return model, cls, dv


def derivative(p, name):
    """Five-point central difference of the data vector in one parameter.

    Parameters
    ----------
    p : dict
        Values of the parameters, by name (keys of fiducial).
    name : str
        Parameter to differentiate.

    Returns
    -------
    array
        Derivative of the data vector.
    """
    h = steps[name]
    values = [compute({**p, name: p[name] + k * h}) for k in (-2, -1, 1, 2)]
    return (values[0] - 8 * values[1] + 8 * values[2] - values[3]) / (12 * h)


def compute(p):
    """Data vector values for the parameters p.

    Parameters
    ----------
    p : dict
        Values of the parameters, by name (keys of fiducial).

    Returns
    -------
    array
        Data vector values.
    """
    model, cls, dv = setup(p)
    return dv.compute(model, cls)


model, cls, dv = setup(fiducial)
dv.compute(model, cls)
cov = cb.covariance.covariance(dv, cls, survey)
n2 = sum(label.startswith("cl") for label in dv.labels())          # power spectra come first
names = list(fiducial)
D = np.array([derivative(fiducial, name) for name in names])
for title, n in (("power spectra", n2), ("power spectra + bispectra + skew spectra", len(cov))):
    F = D[:, :n] @ np.linalg.solve(cov[:n, :n], D[:, :n].T)
    sigma = np.sqrt(np.diag(np.linalg.inv(F)))
    print(f"{title} ({n} values): " + ", ".join(f"sigma({k}) = {s:.4f}" for k, s in zip(names, sigma)))
