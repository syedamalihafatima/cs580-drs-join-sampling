"""
Graph loading and generation.

A "graph" here is just a list of directed edges, i.e. a list of (u, v) pairs of
integers. That list is exactly the binary relation R that our join queries use.

Four things live in this file:

  load_edge_list   read a SNAP-style .txt file from disk
  gen_er           Erdos-Renyi random graph (all vertices roughly equal degree)
  gen_zipf         skewed graph (a few vertices have huge degree)
  gen_core_padding the special generator for our main experiment: it keeps the
                   number of edges (IN) fixed while changing the number of
                   triangles (OUT)
"""

import math
import random

import numpy as np


def load_edge_list(path):
    """Read a SNAP edge list. Lines starting with # or % are comments."""
    edges = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line[0] in "#%":
                continue
            parts = line.split()
            edges.append((int(parts[0]), int(parts[1])))
    return dedup(edges)


def dedup(edges):
    """Remove duplicate edges and self-loops, and sort for reproducibility."""
    return sorted({(u, v) for (u, v) in edges if u != v})


def gen_er(n, m, seed=0):
    """Erdos-Renyi: m random directed edges over n vertices. Degrees are even."""
    rng = random.Random(seed)
    edges = set()
    while len(edges) < m:
        u = rng.randrange(n)
        v = rng.randrange(n)
        if u != v:
            edges.add((u, v))
    return sorted(edges)


def gen_zipf(n, m, alpha=1.2, seed=0):
    """
    Skewed graph. Vertex i is picked with probability proportional to
    1 / (i+1)^alpha, so vertex 0 is in a huge number of edges and most
    vertices are in very few. Bigger alpha means more skew.
    """
    rng = np.random.default_rng(seed)
    weights = 1.0 / np.power(np.arange(1, n + 1), alpha)
    weights = weights / weights.sum()

    edges = set()
    batch = max(2 * m, 1000)
    while len(edges) < m:
        us = rng.choice(n, size=batch, p=weights)
        vs = rng.choice(n, size=batch, p=weights)
        for u, v in zip(us, vs):
            if u != v:
                edges.add((int(u), int(v)))
                if len(edges) >= m:
                    break
    return sorted(edges)


def gen_core_padding(m_total, m_core, core_n=None, seed=0):
    """
    The generator for the MAIN experiment.

    Idea: split the edges into two groups.

      core     a small dense random graph. All triangles come from here, so the
               number of triangles (OUT) is controlled by how many edges we put
               in the core.
      padding  a bipartite graph L -> R on completely separate vertices. A
               bipartite graph with all edges pointing one way contains no
               triangle at all (the middle vertex has no outgoing edge), and it
               shares no vertex with the core, so it adds nothing to OUT.

    Total edges = m_total always, so IN stays fixed and therefore the AGM bound
    stays fixed too. Only m_core changes, so only OUT changes. That is exactly
    what we need to plot runtime against AGM/OUT.

    Returns the edge list.
    """
    assert 0 <= m_core <= m_total
    rng = random.Random(seed)

    # If the caller did not fix the core size, pick the smallest one that can
    # hold m_core directed edges, with a little headroom.
    if core_n is None:
        core_n = int(math.ceil((1 + math.sqrt(1 + 4 * m_core)) / 2 * 1.15)) + 5

    # --- core: dense random graph on vertices 0 .. core_n-1
    core = set()
    guard = 0
    while len(core) < m_core and guard < 100 * m_total + 1000:
        u = rng.randrange(core_n)
        v = rng.randrange(core_n)
        guard += 1
        if u != v:
            core.add((u, v))
    if len(core) < m_core:
        raise ValueError(
            f"core_n={core_n} is too small to hold {m_core} edges. "
            f"Pass a bigger core_n, or leave it out to size it automatically."
        )

    # --- padding: edges from L to R, two fresh vertex blocks, triangle-free
    m_pad = m_total - len(core)
    base = core_n
    pad_side = max(2, int(np.ceil(np.sqrt(m_pad))) + 1)
    L = range(base, base + pad_side)
    R = range(base + pad_side, base + 2 * pad_side)

    padding = set()
    for u in L:
        for v in R:
            padding.add((u, v))
            if len(padding) >= m_pad:
                break
        if len(padding) >= m_pad:
            break

    edges = sorted(core | padding)
    assert len(edges) == m_total, (len(edges), m_total)
    return edges


def save_edge_list(edges, path):
    with open(path, "w") as f:
        for u, v in edges:
            f.write(f"{u} {v}\n")
