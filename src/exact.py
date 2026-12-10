"""
Exact evaluation: the ground truth.

Everything here computes the real answer, slowly or quickly. We need these for
two reasons:

  1. they give us the true OUT, so we can measure how good DRS's estimate is;
  2. the brute-force versions prove the fast versions are correct.

Contents:
  triangles_brute_force   every triangle, the obvious slow way   (tiny graphs)
  count_triangles         GenericJoin for the triangle           O(IN^1.5)
  list_triangles          same, but returns the triangles
  count_four_cycles       GenericJoin for the 4-cycle
  line_join_count         Yannakakis counting for a k-line join  O(IN)
  star_join_count         counting for a star query              O(IN)
"""

from collections import defaultdict


def _adj(edges):
    """vertex -> set of out-neighbours"""
    out = defaultdict(set)
    for (u, v) in edges:
        out[u].add(v)
    return out


# ---------------------------------------------------------------- brute force
def triangles_brute_force(edges):
    """
    Try every triple of vertices. Cost is O(V^3), so only use this on graphs
    with a few hundred vertices. This is the thing we trust.
    """
    E = set(edges)
    V = sorted({v for e in edges for v in e})
    out = []
    for x in V:
        for y in V:
            if (x, y) not in E:
                continue
            for z in V:
                if (y, z) in E and (x, z) in E:
                    out.append((x, y, z))
    return out


# --------------------------------------------------------------- GenericJoin
def list_triangles(edges):
    """
    GenericJoin for q(x,y,z) :- R(x,y), R(y,z), R(x,z).

    For every edge (x,y) we need the z values that are out-neighbours of BOTH
    y and x, i.e. the intersection of two adjacency sets. Walking the smaller
    set and probing the larger one is the worst-case-optimal move: total cost
    is O(IN^1.5), matching the AGM bound for the triangle.
    """
    adj = _adj(edges)
    res = []
    for (x, y) in edges:
        ys = adj.get(y)
        xs = adj.get(x)
        if not ys or not xs:
            continue
        if len(ys) <= len(xs):
            small, large = ys, xs
        else:
            small, large = xs, ys
        for z in small:
            if z in large:
                res.append((x, y, z))
    return res


def count_triangles(edges):
    """Same as list_triangles but only counts, so it uses no extra memory."""
    adj = _adj(edges)
    total = 0
    for (x, y) in edges:
        ys = adj.get(y)
        xs = adj.get(x)
        if not ys or not xs:
            continue
        if len(ys) <= len(xs):
            small, large = ys, xs
        else:
            small, large = xs, ys
        for z in small:
            if z in large:
                total += 1
    return total


def count_four_cycles(edges):
    """
    q(x,y,z,w) :- R(x,y), R(y,z), R(z,w), R(w,x)

    Done the decomposition way: for every pair (x, z) count how many y connect
    x -> y -> z, and how many w connect z -> w -> x. The number of 4-cycles
    through (x, z) is the product. This is O(IN^2) in the worst case.
    """
    adj = _adj(edges)
    mid = defaultdict(int)          # (x, z) -> number of y with x->y->z
    for (x, y) in edges:
        for z in adj.get(y, ()):
            mid[(x, z)] += 1

    total = 0
    for (x, z), c1 in mid.items():
        c2 = mid.get((z, x), 0)
        if c2:
            total += c1 * c2
    return total


# ---------------------------------------------------- Yannakakis for counting
def line_join_count(relations):
    """
    Counts answers of a line join
        q(A1..Ak+1) :- R1(A1,A2), R2(A2,A3), ..., Rk(Ak,Ak+1)
    in O(IN) total, by one right-to-left pass.

    `relations` is a list of edge lists, one per atom, in order.

    How it works: walking from the right, we keep for each value v the number
    of ways to finish the answer from v onwards. For the last relation that is
    just 1 per tuple. Moving one relation left, a tuple (a, b) can be finished
    in (number of ways from b) ways, so we add that to a's total. This is
    exactly the bottom-up counting DP on the join tree.
    """
    counts = None
    for R in reversed(relations):
        nxt = defaultdict(int)
        if counts is None:
            for (a, _b) in R:
                nxt[a] += 1
        else:
            for (a, b) in R:
                c = counts.get(b, 0)
                if c:
                    nxt[a] += c
        counts = nxt
    return sum(counts.values())


def star_join_count(relations):
    """
    Counts answers of a star join
        q(c, x1, x2, x3) :- R1(c,x1), R2(c,x2), R3(c,x3)
    in O(IN): for each centre value the answers multiply.
    """
    per_centre = []
    for R in relations:
        d = defaultdict(int)
        for (c, _x) in R:
            d[c] += 1
        per_centre.append(d)

    centres = set(per_centre[0])
    for d in per_centre[1:]:
        centres &= set(d)

    total = 0
    for c in centres:
        prod = 1
        for d in per_centre:
            prod *= d[c]
        total += prod
    return total


def line_join_enumerate(relations):
    """Every answer of a line join, the slow way. Small inputs only."""
    results = [[a, b] for (a, b) in relations[0]]
    for R in relations[1:]:
        nxt = defaultdict(list)
        for (a, b) in R:
            nxt[a].append(b)
        grown = []
        for partial in results:
            for b in nxt.get(partial[-1], ()):
                grown.append(partial + [b])
        results = grown
    return [tuple(r) for r in results]
