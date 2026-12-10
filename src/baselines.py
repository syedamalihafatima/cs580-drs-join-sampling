"""
The baselines we compare DRS against.

1. materialise_then_sample
   Compute every answer, then pick one at random. Always uniform, always
   correct, and hopeless on big inputs because it has to build the whole
   output first. This is our correctness oracle.

2. naive_triangle_sample
   The cheap and obvious sampler: pick a random edge (x, y), then a random
   out-neighbour z of y, and keep it if (x, z) is also an edge.
   It is fast, but it is NOT uniform: a triangle whose y has few out-neighbours
   is more likely to be picked than one whose y has many. Showing this bias
   experimentally is the point of including it, because the whole reason DRS
   has a rejection step is to remove exactly this kind of bias.

3. naive_independent_sample
   The textbook rejection sampler: draw one tuple from each atom independently
   and keep it only if they agree on the shared variables. It IS uniform, but
   its acceptance probability is OUT / IN^3, so on any real graph it
   essentially never accepts. Included to show why nobody uses it.
"""

import random


def materialise_then_sample(answers, rng):
    """Uniform sample from an already-computed answer list."""
    if not answers:
        return None
    return answers[rng.randrange(len(answers))]


def naive_triangle_sample(edges, adj_list, adj_set, rng):
    """
    One attempt of the cheap sampler. Returns a triangle (x, y, z) or None.

    Cost is O(1) per attempt. Not uniform: the chance of returning a given
    triangle depends on the out-degree of its middle vertex.
    """
    x, y = edges[rng.randrange(len(edges))]
    ys = adj_list.get(y)
    if not ys:
        return None
    z = ys[rng.randrange(len(ys))]
    if z in adj_set.get(x, ()):      # needs (x, z) to be an edge as well
        return (x, y, z)
    return None


def naive_independent_sample(edges, rng):
    """
    One attempt of the textbook rejection sampler: three independent edges that
    have to line up. Uniform, but the acceptance rate is about OUT / IN^3.
    """
    n = len(edges)
    x1, y1 = edges[rng.randrange(n)]
    y2, z2 = edges[rng.randrange(n)]
    x3, z3 = edges[rng.randrange(n)]
    if y1 == y2 and x1 == x3 and z2 == z3:
        return (x1, y1, z2)
    return None


def adjacency(edges):
    """
    Returns (adj_list, adj_set).

    adj_list is needed to pick a random out-neighbour in O(1);
    adj_set is needed to test "is this an edge" in O(1).
    """
    adj_list, adj_set = {}, {}
    for (u, v) in edges:
        adj_list.setdefault(u, []).append(v)
        adj_set.setdefault(u, set()).add(v)
    return adj_list, adj_set
