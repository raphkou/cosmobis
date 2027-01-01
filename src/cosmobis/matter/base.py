"""MatterBispectrum interface."""
import numpy as np


class MatterBispectrum:
    """Matter part of the bispectrum.

    The tree-level bispectrum of the fields is built from their kernels (F2 included) and P(k).
    A model beyond tree level adds L_A L_B L_C (B_model - B_tree) through correction(); it then
    sets separable = False, so that the bispectra and skew spectra add this correction triplet by triplet.
    """
    separable = True
    nonlinear_pk = False
    z_nodes = None      # redshift nodes of the correction per bispectrum (limber.correction_z_weights); None: all

    def correction(self, L1, L2, L3, chi, pk1, pk2, pk3, z, backend):
        """B_model - B_tree for matter on Limber triangles k_i = L_i / chi(z), in Mpc^6.

        Parameters
        ----------
        L1, L2, L3 : array, shape (N,)
            l_i + 1/2 of the triplets.
        chi : array, shape (Nz,)
            Comoving distance in Mpc.
        pk1, pk2, pk3 : array, shape (N, Nz)
            P(k_i, z) of the tree-level terms (linear, or non-linear if nonlinear_pk), in Mpc^3.
        z : array, shape (Nz,)
            Redshifts.
        backend : Backend
            Cosmology backend.

        Returns
        -------
        array, shape (N, Nz)
            B_model - B_tree (zero for tree level).
        """
        return np.zeros(np.shape(pk1))
