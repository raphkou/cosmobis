"""Limber projection of the angular bispectrum; the formula and the fast path are in docs/conventions.md
(section "Limber projection of the bispectrum")."""
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline

from .kernels import Leg

# The two linear legs (a, b) when leg 0, 1 or 2 is the quadratic one (same convention as kernels.LEG_ORDER).
LINEAR_LEGS = {0: (1, 2), 1: (0, 2), 2: (0, 1)}
# Offset in Mpc of the coordinate log(chi + offset) of the redshift nodes of the matter correction: about uniform in
# log chi far away, closer to uniform in chi near the observer, where the lensing weights are broad.
NODE_CHI_OFFSET = 300.0


class SeparableTerm(NamedTuple):
    """One term 2 T(l1, l2, l3) G(l_a, l_b) of the tree-level bispectrum; unpacks as (quadratic_leg, angular_term, G).

    Parameters
    ----------
    quadratic_leg : int
        Leg c that carries the quadratic kernel: 0, 1 or 2.
    angular_term : str
        Angular term T of the quadratic kernel: 'F2', 'delta2', 's2' or 'tatt_t'.
    G : array, shape (lmax + 1, lmax + 1)
        G[l_a, l_b] = sum_z weight(z) P(k_a, z) P(k_b, z), indexed by the multipoles of the linear legs a < b.
    """
    quadratic_leg: int
    angular_term: str
    G: np.ndarray


def angular_term_names(model, tracers):
    """Sorted names of the angular terms of the quadratic kernels of the tracers, e.g. ['F2', 'delta2', 's2'].

    Parameters
    ----------
    model : Model
        Cosmology backend and matter bispectrum.
    tracers : iterable of Tracer
        Tracers.

    Returns
    -------
    list of str
        Sorted names.
    """
    names = set()
    for tracer in tracers:
        for field in tracer.fields(model):
            for angular_term, _ in field.quadratic:
                names.add(angular_term)
    return sorted(names)


def z_weights_per_term(fields, limber_weight):
    """z-weight of each (quadratic leg, angular term), summed over all field triplets:

        weight(z) = sum over (field_1, field_2, field_3) of A_1 A_2 A_3 w W_1 W_2 W_3 L_a L_b Q_T,

    with c the quadratic leg, a and b the linear legs and Q_T the factor of the angular term T in the quadratic
    kernel of field c. Returns a dict {(quadratic_leg, angular_term): weight array on z}, in order of first
    appearance.

    Parameters
    ----------
    fields : tuple of 3 lists of Field
        Fields of the three tracers.
    limber_weight : array
        Limber z-weights w(z) = dz H^2 / chi^4 (Model.limber table 'weight').

    Returns
    -------
    dict
        {(quadratic_leg, angular_term): weight array on z}.
    """
    weights = {}
    for triplet in product(*fields):
        field_1, field_2, field_3 = triplet
        # part shared by the three choices of the quadratic leg: w W_1 W_2 W_3 A_1 A_2 A_3
        shared = (limber_weight * field_1.window * field_2.window * field_3.window
                  * field_1.amplitude * field_2.amplitude * field_3.amplitude)
        for quadratic_leg, (leg_a, leg_b) in LINEAR_LEGS.items():
            with_linear_kernels = shared * triplet[leg_a].linear * triplet[leg_b].linear
            for angular_term, factor in triplet[quadratic_leg].quadratic:
                key = (quadratic_leg, angular_term)
                weights[key] = weights.get(key, 0.0) + with_linear_kernels * factor
    return weights


def separable_terms(fields, tables, lmax):
    """Terms of the tree-level bispectrum, each with its matrix G[l_a, l_b] = sum_z weight(z) P(k_a, z) P(k_b, z)
    over all multipoles up to lmax: one matrix product per term. Returns a list of SeparableTerm.

    Parameters
    ----------
    fields : tuple of 3 lists of Field
        Fields of the three tracers.
    tables : dict
        Model.limber tables.
    lmax : int
        Largest multipole of the triplets.

    Returns
    -------
    list of SeparableTerm
        One per (quadratic leg, angular term).
    """
    pk = tables["pk"][:lmax + 1]                        # P[(l + 1/2) / chi(z), z], shape (lmax + 1, Nz)
    terms = []
    for (quadratic_leg, angular_term), weight in z_weights_per_term(fields, tables["weight"]).items():
        G = (pk * weight) @ pk.T                        # sum_z P[l_a, z] weight[z] P[l_b, z]
        terms.append(SeparableTerm(quadratic_leg, angular_term, G))
    return terms


def evaluate(terms, l1, l2, l3):
    """Bispectrum on triplets, B = sum over the terms of 2 T(l1, l2, l3) G[l_a, l_b].

    Parameters
    ----------
    terms : list of SeparableTerm
        Output of separable_terms, with lmax at least that of the triplets.
    l1, l2, l3 : array of int
        Multipoles.

    Returns
    -------
    array, shape (N,)
        Bispectrum.
    """
    multipoles = (l1, l2, l3)
    # the triangle seen from each possible quadratic leg; it computes its angular terms on first use
    triangle_from_leg = [Leg(l1, l2, l3, position) for position in range(3)]
    B = np.zeros(len(l1))
    for quadratic_leg, angular_term, G in terms:
        leg_a, leg_b = LINEAR_LEGS[quadratic_leg]
        T = triangle_from_leg[quadratic_leg].term(angular_term)
        B += 2.0 * T * G[multipoles[leg_a], multipoles[leg_b]]
    return B


def generic(fields, l1, l2, l3, tables, z, model):
    """Bispectrum triplet by triplet, with (N, Nz) arrays; works for any matter model. It is the formula of the
    module docstring, plus the matter bispectrum beyond tree level (correction_bispectrum).

    Parameters
    ----------
    fields : tuple of 3 lists of Field
        Fields of the three tracers.
    l1, l2, l3 : array of int
        Multipoles.
    tables : dict
        Model.limber tables.
    z : array
        Redshift grid.
    model : Model
        Gives the matter correction beyond tree level.

    Returns
    -------
    array, shape (N,)
        Bispectrum.
    """
    multipoles = (l1, l2, l3)
    pk = [tables["pk"][l] for l in multipoles]                              # P(k, z) of each leg, (N, Nz)
    triangle_from_leg = [Leg(l1, l2, l3, position) for position in range(3)]
    B = np.zeros(len(l1))
    for triplet in product(*fields):
        field_1, field_2, field_3 = triplet
        # tree-level bispectrum of this field triplet at each z, before the windows and the z-sum: (N, Nz)
        integrand = 0.0
        for quadratic_leg, (leg_a, leg_b) in LINEAR_LEGS.items():
            quadratic_kernel = sum(triangle_from_leg[quadratic_leg].term(angular_term)[:, None] * factor
                                   for angular_term, factor in triplet[quadratic_leg].quadratic)
            integrand = integrand + (2.0 * quadratic_kernel * triplet[leg_a].linear * triplet[leg_b].linear
                                     * pk[leg_a] * pk[leg_b])
        z_weight = tables["weight"] * field_1.window * field_2.window * field_3.window
        B += (integrand * z_weight).sum(axis=1) * field_1.amplitude * field_2.amplitude * field_3.amplitude
    if not model.matter.separable:
        B += correction_bispectrum(fields, l1, l2, l3, tables, z, model)
    return B


def correction_z_weight(fields, limber_weight):
    """z-weight of the matter correction beyond tree level,

        weight(z) = w(z) prod over the three legs of (sum over the fields of the leg of A W L),

    so that the correction adds sum_z weight(z) correction(l1, l2, l3, z) to B, whatever the multipoles.

    Parameters
    ----------
    fields : tuple of 3 lists of Field
        Fields of the three tracers.
    limber_weight : array
        Limber z-weights w(z) = dz H^2 / chi^4 (Model.limber table 'weight').

    Returns
    -------
    array
        weight on z.
    """
    weight = limber_weight
    for leg in fields:
        weight = weight * sum(f.amplitude * f.window * f.linear for f in leg)
    return weight


def correction_z_weights(fields_list, tables, z_nodes=None):
    """correction_z_weight of several bispectra as columns of a matrix (Nz, n), and the redshifts where the matter
    correction is needed. With z_nodes, each bispectrum keeps about z_nodes redshifts (correction_nodes) and the
    weights of the others are moved onto them, the correction being a cubic spline in between.

    Parameters
    ----------
    fields_list : list of tuple of 3 lists of Field
        Fields of the three tracers, for each bispectrum.
    tables : dict
        Model.limber tables ('weight' and 'chi').
    z_nodes : int or None
        Redshift nodes per bispectrum; None keeps every redshift.

    Returns
    -------
    weights : array, shape (Nz, n)
        Weights of the correction on z, zero outside the redshifts used.
    used : array of bool, shape (Nz,)
        Redshifts where any weight is not zero.
    """
    weights = np.stack([correction_z_weight(fields, tables["weight"]) for fields in fields_list], axis=1)
    if z_nodes is None:
        return weights, (weights != 0).any(axis=1)
    x = np.log(tables["chi"] + NODE_CHI_OFFSET)
    on_nodes = np.zeros_like(weights)
    for column, w in enumerate(weights.T):
        nodes = correction_nodes(w, x, z_nodes)
        if len(nodes) < 4:                              # too few redshifts for a spline: keep them all
            on_nodes[:, column] = w
            continue
        # spline through the nodes evaluated on the grid, I (Nz, n_nodes); sum_z w I f_nodes = (I^T w) . f_nodes
        spline = CubicSpline(x[nodes], np.eye(len(nodes)))(np.clip(x, x[nodes[0]], x[nodes[-1]]))
        on_nodes[nodes, column] = spline.T @ w
    return on_nodes, (on_nodes != 0).any(axis=1)


def correction_nodes(weight, x, n_nodes, tail=1e-8):
    """Indices of about n_nodes redshifts, uniform in x over the support of the weight: the range outside which
    the summed |weight| is below tail of its total.

    Parameters
    ----------
    weight : array, shape (Nz,)
        correction_z_weight of a bispectrum.
    x : array, shape (Nz,)
        Increasing coordinate of the nodes, log(chi + NODE_CHI_OFFSET).
    n_nodes : int
        Number of nodes before duplicates are merged.
    tail : float
        Fraction of the summed |weight| left out on each side.

    Returns
    -------
    array of int
        Node indices, increasing; all the redshifts where the weight is not zero if they are fewer than n_nodes.
    """
    nonzero = np.flatnonzero(weight)
    if len(nonzero) <= n_nodes:
        return nonzero
    cumulative = np.cumsum(np.abs(weight)) / np.abs(weight).sum()
    first, last = np.argmax(cumulative > tail), np.argmax(cumulative >= 1 - tail)
    return np.unique(np.clip(np.searchsorted(x, np.linspace(x[first], x[last], n_nodes)), first, last))


def matter_correction(l1, l2, l3, tables, z, model, used):
    """model.matter.correction on the triplets at the redshifts z[used], shape (N, used.sum()).

    Parameters
    ----------
    l1, l2, l3 : array of int
        Multipoles.
    tables : dict
        Model.limber tables.
    z : array
        Redshift grid.
    model : Model
        Gives the matter correction.
    used : array of bool
        Redshifts to compute (correction_z_weights).

    Returns
    -------
    array, shape (N, used.sum())
        B_model - B_tree of matter, in Mpc^6.
    """
    pk = [tables["pk"][l][:, used] for l in (l1, l2, l3)]
    return model.matter.correction(l1 + 0.5, l2 + 0.5, l3 + 0.5, tables["chi"][used], *pk, z[used], model.backend)


def correction_bispectrum(fields, l1, l2, l3, tables, z, model):
    """Matter correction beyond tree level, sum_z correction_z_weight(z) correction(l1, l2, l3, z).

    Parameters
    ----------
    fields : tuple of 3 lists of Field
        Fields of the three tracers.
    l1, l2, l3 : array of int
        Multipoles.
    tables : dict
        Model.limber tables.
    z : array
        Redshift grid.
    model : Model
        Gives the matter correction.

    Returns
    -------
    array, shape (N,)
        Correction to the bispectrum.
    """
    weights, used = correction_z_weights([fields], tables, model.matter.z_nodes)
    return (matter_correction(l1, l2, l3, tables, z, model, used) @ weights[used])[:, 0]
