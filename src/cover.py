"""
Fractional edge cover and the AGM bound.

A fractional edge cover gives every atom F a weight u_F >= 0 such that every
variable is covered: the weights of the atoms containing it add up to at least
1. The AGM bound is then

    AGM(H) = product over atoms of |R_F| ^ u_F

and it is an upper bound on the number of answers. rho* is the smallest total
weight, so the AGM bound with the best cover is the smallest such bound.

We solve the LP ONCE per query, at the start, with scipy. During sampling we
reuse those fixed weights, so no LP is solved inside the descent.

For the triangle the LP gives 1/2 on each of the three atoms, so
rho* = 3/2 and AGM = N^1.5, which is the familiar number from class.
"""

import math
from scipy.optimize import linprog


def fractional_edge_cover(atom_vars):
    """
    atom_vars: list of tuples of variable names, one per atom.
               e.g. the triangle is [("x","y"), ("y","z"), ("x","z")]

    Returns (weights, rho_star) where weights is a list, one per atom.
    """
    variables = sorted({v for atom in atom_vars for v in atom})
    n_atoms = len(atom_vars)

    # minimise sum of u_F
    c = [1.0] * n_atoms

    # one constraint per variable: sum of u_F over atoms containing it >= 1
    # linprog wants "<=", so we write it as -sum(u_F) <= -1
    A_ub, b_ub = [], []
    for v in variables:
        A_ub.append([-1.0 if v in atom else 0.0 for atom in atom_vars])
        b_ub.append(-1.0)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, None)] * n_atoms)
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")

    weights = [float(round(w, 10)) for w in res.x]
    return weights, float(res.fun)


def agm(relations, weights, binding=None):
    """
    AGM(H_s) = product of |R_F semijoin s| ^ u_F.

    Computed in log space so that big graphs do not overflow, then exponentiated.
    Returns 0.0 if some atom has no matching tuple at all.
    """
    binding = binding or {}
    total = 0.0
    for R, u in zip(relations, weights):
        if u == 0:
            continue
        d = R.degree(binding)
        if d == 0:
            return 0.0
        total += u * math.log(d)
    return math.exp(total)


def agm_ratio(relations, weights, binding, var, value):
    """
    AGM(H_{s + (var=value)}) / AGM(H_s), computed directly.

    Only atoms containing `var` change, so the other factors cancel. This is
    what DRS needs at every step, and doing it this way avoids computing two
    big products and dividing them.

    Also returns the relative degrees, since DRS needs those anyway:
        rdeg_F = |R_F semijoin (s + var=value)| / |R_F semijoin s|
    """
    extended = dict(binding)
    extended[var] = value

    ratio = 1.0
    rdegs = {}
    for i, (R, u) in enumerate(zip(relations, weights)):
        if var not in R.variables():
            continue
        before = R.degree(binding)
        after = R.degree(extended)
        if before == 0:
            return 0.0, {}
        rd = after / before
        rdegs[i] = rd
        if u != 0:
            if rd == 0:
                return 0.0, rdegs
            ratio *= rd ** u
    return ratio, rdegs
