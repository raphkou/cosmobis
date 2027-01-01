"""Prediction of the angular power spectra with CCL: 1-loop Eulerian PT for clustering and IA."""
from itertools import combinations_with_replacement

import numpy as np

from ..tracers import NumberCounts, Shear
from .base import Cls


def _components(tracer, backend, ccl):
    """(CCL tracer, PT tracer, factor) of each field of a tracer.

    Parameters
    ----------
    tracer : NumberCounts or Shear
        Tracer to translate.
    backend : CCLBackend
        Backend holding the ccl.Cosmology.
    ccl : module
        The imported pyccl module.

    Returns
    -------
    list of (ccl.Tracer, ccl.nl_pt tracer, float)
        CCL tracer, PT tracer and overall factor of each field.
    """
    z, cosmo = tracer.z, backend.cosmo
    if isinstance(tracer, NumberCounts):
        p = tracer.bias.values
        nz = tracer.nz_normalised()
        pt = ccl.nl_pt.PTNumberCountsTracer(b1=p["b1"], b2=p["b2"], bs=p["bs2"], b3nl=p["b3nl"], bk2=p["bk2"])
        t = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, nz), bias=(z, np.ones_like(z)))
        out = [(t, pt, 1.0)]
        if tracer.s_mag is not None:
            s = np.broadcast_to(np.asarray(tracer.s_mag, dtype=float), z.shape).copy()
            mag = ccl.NumberCountsTracer(cosmo, has_rsd=False, dndz=(z, nz), bias=None, mag_bias=(z, s))
            out.append((mag, ccl.nl_pt.PTMatterTracer(), 1.0))
        return out
    if isinstance(tracer, Shear):
        nz = tracer.nz_normalised()
        out = [(ccl.WeakLensingTracer(cosmo, dndz=(z, nz), has_shear=True), ccl.nl_pt.PTMatterTracer(),
                1.0 + tracer.m)]
        if tracer.ia is not None:
            C1, C2, C1delta = tracer.ia.amplitudes(z, backend)
            ia = ccl.WeakLensingTracer(cosmo, dndz=(z, nz), ia_bias=(z, np.ones_like(z)), use_A_ia=False,
                                       has_shear=False)
            out.append((ia, ccl.nl_pt.PTIntrinsicAlignmentTracer(c1=(z, C1), c2=(z, C2), cdelta=(z, C1delta)),
                        1.0 + tracer.m))
        return out
    raise TypeError(f"no CCL prediction for {type(tracer).__name__}")


def predict_ccl(backend, tracers, ells):
    """Angular power spectra of all pairs of tracers, with CCL. Matter x matter uses the non-linear P(k);
    every pair involving galaxies or IA uses 1-loop Eulerian PT (needs fast-pt).

    Parameters
    ----------
    backend : CCLBackend
        CCL backend (CAMB by default).
    tracers : list of Tracer
        Tracers, with distinct names.
    ells : array of int
        Consecutive multipoles.

    Returns
    -------
    Cls
        Power spectra of all pairs of tracers, by name.
    """
    import pyccl as ccl
    if not hasattr(backend, "cosmo"):
        raise TypeError(f"predict_ccl needs a CCLBackend, not {type(backend).__name__}")
    cosmo = backend.cosmo
    ept_nl = ccl.nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, cosmo=cosmo)
    ept = ccl.nl_pt.EulerianPTCalculator(with_NC=True, with_IA=True, cosmo=cosmo, b1_pk_kind="pt")
    comps = {t.name: _components(t, backend, ccl) for t in tracers}
    ells = np.asarray(ells)
    spectra = {}
    for a, b in combinations_with_replacement([t.name for t in tracers], 2):
        cl = 0.0
        for ta, pa, fa in comps[a]:
            for tb, pb, fb in comps[b]:
                both_matter = isinstance(pa, ccl.nl_pt.PTMatterTracer) and isinstance(pb, ccl.nl_pt.PTMatterTracer)
                pk = (ept_nl if both_matter else ept).get_biased_pk2d(tracer1=pa, tracer2=pb)
                cl = cl + fa * fb * ccl.angular_cl(cosmo, ta, tb, ells, p_of_k_a=pk)
        spectra[(a, b)] = cl
    return Cls(ells, spectra)
