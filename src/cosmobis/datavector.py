"""DataVector: ordered blocks of power spectra, bispectra and skew spectra."""
import numpy as np

from .bispectrum import BispectrumKernels, binned_bispectra
from .skew import SkewKernels, binned_skew_spectra


class DataVector:
    """Power spectra, then bispectra, then skew spectra, each in the order they were added.

    The kernels of the bispectra and skew spectra (BispectrumKernels, SkewKernels) depend only on the binnings,
    the filters and the tracer types: compute() builds them at its first call, keeps them in self.kernels and
    reuses them at the next calls (e.g. the cosmologies of the derivatives). Adding blocks resets them.
    """

    def __init__(self):
        self.cl_blocks, self.bk_blocks, self.sk_blocks = [], [], []
        self._bk_entries = None
        self.kernels = {}

    def add_cls(self, pairs, binning):
        """Add binned power spectra.

        Parameters
        ----------
        pairs : list of (Tracer, Tracer)
            Pairs of tracers.
        binning : EllBinning
            Multipole bins.
        """
        self.cl_blocks += [(a, b, binning) for a, b in pairs]

    def add_bispectra(self, triples, binning, remove_duplicates=True):
        """Add binned bispectra.

        Parameters
        ----------
        triples : list of (Tracer, Tracer, Tracer)
            Tracers of the legs l1, l2, l3.
        binning : EllBinning
            Multipole bins, shared by the three legs.
        remove_duplicates : bool
            Keep one bin triple among those equal under a permutation of identical tracers.
        """
        self.bk_blocks.append((list(triples), binning, remove_duplicates))
        self._bk_entries = None
        self.kernels = {}

    def add_skew_spectra(self, triples, binning, lmin, lmax, filters=(None, None, None)):
        """Add binned skew spectra (A B) x C.

        Parameters
        ----------
        triples : list of (Tracer, Tracer, Tracer)
            Tracers A, B and C.
        binning : EllBinning
            Bins of the multipole of the skew spectrum.
        lmin, lmax : int
            Range of l1 and l2.
        filters : tuple of 3 Filter or None
            Filters of A, B and C.
        """
        self.sk_blocks += [(t, filters, binning, lmin, lmax) for t in triples]
        self.kernels = {}

    def compute(self, model, cls):
        """Values of the data vector.

        Parameters
        ----------
        model : Model
            Cosmology backend and matter bispectrum.
        cls : Cls
            Power spectra of the 2pt blocks.

        Returns
        -------
        array
            C_l, bispectrum and skew spectrum blocks, in the order they were added.
        """
        out = [cls.binned(a.name, b.name, binning) for a, b, binning in self.cl_blocks]
        entries = []
        for k, (triples, binning, dedup) in enumerate(self.bk_blocks):
            if ("bk", k) not in self.kernels:
                self.kernels[("bk", k)] = BispectrumKernels.for_tracers(model, triples, binning)
            for r in binned_bispectra(model, triples, binning, dedup, self.kernels[("bk", k)]):
                out.append(r.values)
                entries += [(tuple(t.name for t in r.tracers), tuple(b), binning) for b in r.bins]
        self._bk_entries = entries
        # skew spectra sharing a binning and a range of l1, l2 are computed together
        groups = {}
        for n, (t, f, binning, lmin, lmax) in enumerate(self.sk_blocks):
            groups.setdefault((id(binning), lmin, lmax), []).append(n)
        sk = [None] * len(self.sk_blocks)
        for key, idx in groups.items():
            _, _, binning, lmin, lmax = self.sk_blocks[idx[0]]
            items = [self.sk_blocks[n][:2] for n in idx]
            if ("sk",) + key not in self.kernels:
                self.kernels[("sk",) + key] = SkewKernels.for_items(model, items, binning, lmin, lmax)
            values = binned_skew_spectra(model, items, binning, lmin, lmax, self.kernels[("sk",) + key])
            for n, v in zip(idx, values):
                sk[n] = v
        out += sk
        return np.concatenate(out) if out else np.zeros(0)

    def groups(self):
        """(kind, items) of each block type, as the covariance functions take them; bispectrum bins are known
        after compute().

        Returns
        -------
        list of (str, list)
            ('cl', 'bk' or 'sk', the entries the matching covariance function takes).
        """
        out = []
        if self.cl_blocks:
            out.append(("cl", [(a.name, b.name, binning) for a, b, binning in self.cl_blocks]))
        if self.bk_blocks:
            if self._bk_entries is None:
                raise RuntimeError("call compute() first: the bins kept in the bispectra are known after it")
            out.append(("bk", self._bk_entries))
        if self.sk_blocks:
            out.append(("sk", [(tuple(t.name for t in tr), f, binning, lmin, lmax)
                               for tr, f, binning, lmin, lmax in self.sk_blocks]))
        return out

    def labels(self):
        """One text label per value, e.g. 'cl g0 s1 3', 'bk g0 s1 s1 0 2 3', 'sk g0 g0 s1 4'.

        Returns
        -------
        list of str
            Labels, in data-vector order.
        """
        out = []
        for kind, items in self.groups():
            for item in items:
                names = " ".join(item[0]) if kind != "cl" else f"{item[0]} {item[1]}"
                if kind == "cl":
                    out += [f"cl {names} {k}" for k in range(item[2].n_bins)]
                elif kind == "bk":
                    out.append(f"bk {names} " + " ".join(str(int(b)) for b in item[1]))
                else:
                    out += [f"sk {names} {k}" for k in range(item[2].n_bins)]
        return out
