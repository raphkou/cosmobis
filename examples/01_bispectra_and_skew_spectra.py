"""Binned bispectra and skew spectra of all combinations of 2 lens bins and 2 source bins (synthetic n(z)).
Needs the 'ccl' extra; saves bispectra_and_skew_spectra.npz and, with matplotlib, plots the equilateral bispectra.
"""
from itertools import combinations_with_replacement

import numpy as np

import cosmobis as cb

cosmo = cb.Cosmology(Omega_c=0.265, Omega_b=0.049, h=0.674, n_s=0.965, A_s=2.1e-9)
model = cb.Model(cb.CCLBackend(cosmo))

z = np.linspace(1e-3, 3.0, 300)


def gaussian_nz(mean, sigma):
    """Gaussian n(z) on the grid z (not normalised).

    Parameters
    ----------
    mean : float
        Mean redshift.
    sigma : float
        Standard deviation.

    Returns
    -------
    array
        n(z) on z.
    """
    return np.exp(-0.5 * ((z - mean) / sigma)**2)


bias = [cb.bias.Eulerian(b1=b1, b2=0.2, relations=cb.bias.coevolution) for b1 in (1.4, 1.8)]
lens = [cb.NumberCounts(z, gaussian_nz(m, 0.05 * (1 + m)), b, s_mag=s, name=f"g{i}")
        for i, (m, b, s) in enumerate(zip((0.4, 0.8), bias, (0.25, 0.35)))]
ia = cb.ia.TATT(A1=0.5, A2=-0.5, Adelta=1.0, eta1=-1.0)
source = [cb.Shear(z, gaussian_nz(m, 0.3), ia=ia, m=0.0, name=f"s{i}") for i, m in enumerate((0.7, 1.2))]
tracers = lens + source

# Bispectra: every unordered triple of tracers, one pass over the multipole triplets
binning = cb.EllBinning.linear(lmin=20, lmax=400, width=40)
triples = list(combinations_with_replacement(tracers, 3))
results = cb.binned_bispectra(model, triples, binning)
out = {}
for r in results:
    key = "bk_" + "_".join(t.name for t in r.tracers)
    out[key + "_bins"], out[key] = r.bins, r.values
print(f"{len(results)} bispectra, {sum(len(r.values) for r in results)} values")

# Skew spectra: (g g) x g, (g g) x s, (s s) x s with 10 arcmin Gaussian smoothing of the squared maps
f = cb.GaussianFilter.from_fwhm_arcmin(10.0)
sk_binning = cb.EllBinning.linear(20, 400, 20)
for a, b, c in [(lens[0], lens[0], lens[0]), (lens[0], lens[0], source[1]), (source[1], source[1], source[1])]:
    key = f"sk_{a.name}_{b.name}_{c.name}"
    out[key] = cb.binned_skew_spectrum(model, (a, b, c), sk_binning, lmin=20, lmax=400, filters=(f, f, None))
out["sk_ell_edges"] = sk_binning.edges
out["bk_ell_edges"] = binning.edges
np.savez("bispectra_and_skew_spectra.npz", **out)
print("saved bispectra_and_skew_spectra.npz")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit
centres = 0.5 * (binning.edges[:-1] + binning.edges[1:])
for r in results:
    eq = (r.bins[:, 0] == r.bins[:, 1]) & (r.bins[:, 1] == r.bins[:, 2])
    if eq.any() and len({t.name for t in r.tracers}) == 1:
        plt.loglog(centres[r.bins[eq, 0]], np.abs(r.values[eq]), label=" ".join(t.name for t in r.tracers))
plt.xlabel(r"$\ell$")
plt.ylabel(r"$|B(\ell, \ell, \ell)|$")
plt.legend()
plt.savefig("equilateral_bispectra.png", dpi=120)
print("saved equilateral_bispectra.png")
