"""
The index layer.

The DRS algorithm assumes four operations cost O(1):

  Degree  how many tuples of R match what we have bound so far
  Access  get those tuples
  Exist   is a particular tuple present
  Sample  pick one of those tuples uniformly at random

All our relations are binary, R(A, B), so "what we have bound so far" is one of
only four situations: nothing bound, A bound, B bound, or both bound. We build
two hash maps (A -> list of Bs, and B -> list of As) plus a set of all pairs,
which makes every one of the four operations O(1).

Building the index is one pass over the tuples, so it is O(IN) per relation,
which is what the paper assumes.
"""

from collections import defaultdict


class BinaryRelation:
    """One relation R(A, B), stored with the indexes DRS needs."""

    def __init__(self, tuples, name="R", var_a="x", var_b="y"):
        self.name = name
        self.var_a = var_a          # which query variable sits in column A
        self.var_b = var_b          # which query variable sits in column B
        self.tuples = list(tuples)

        self.by_a = defaultdict(list)
        self.by_b = defaultdict(list)
        for (a, b) in self.tuples:
            self.by_a[a].append(b)
            self.by_b[b].append(a)
        self.pairs = set(self.tuples)

    # ---------- Degree ----------
    def size(self):
        """|R|, the number of tuples with nothing bound."""
        return len(self.tuples)

    def degree(self, binding):
        """
        |R semijoin s|: how many tuples of R agree with the bound variables.

        `binding` is a dict like {"x": 3}. Only this relation's two variables
        matter; anything else in the dict is ignored.
        """
        a = binding.get(self.var_a)
        b = binding.get(self.var_b)
        if a is None and b is None:
            return len(self.tuples)
        if a is not None and b is None:
            return len(self.by_a.get(a, ()))
        if a is None and b is not None:
            return len(self.by_b.get(b, ()))
        return 1 if (a, b) in self.pairs else 0

    # ---------- Exist ----------
    def exists(self, a, b):
        return (a, b) in self.pairs

    # ---------- Access ----------
    def values_of(self, var, binding):
        """
        All values this relation allows for `var`, given the current binding.
        Returns a list (possibly empty).
        """
        a = binding.get(self.var_a)
        b = binding.get(self.var_b)
        if var == self.var_b:
            if a is not None:
                return self.by_a.get(a, [])
            return [t[1] for t in self.tuples]
        if var == self.var_a:
            if b is not None:
                return self.by_b.get(b, [])
            return [t[0] for t in self.tuples]
        raise ValueError(f"{var} is not a variable of {self.name}")

    # ---------- Sample ----------
    def sample_tuple(self, binding, rng):
        """
        Pick one tuple uniformly at random from R semijoin s.
        Returns (a, b), or None if there is nothing to pick from.
        """
        a = binding.get(self.var_a)
        b = binding.get(self.var_b)

        if a is None and b is None:
            if not self.tuples:
                return None
            return self.tuples[rng.randrange(len(self.tuples))]

        if a is not None and b is None:
            lst = self.by_a.get(a)
            if not lst:
                return None
            return (a, lst[rng.randrange(len(lst))])

        if a is None and b is not None:
            lst = self.by_b.get(b)
            if not lst:
                return None
            return (lst[rng.randrange(len(lst))], b)

        return (a, b) if (a, b) in self.pairs else None

    def variables(self):
        return (self.var_a, self.var_b)

    def __repr__(self):
        return f"{self.name}({self.var_a},{self.var_b}) with {len(self.tuples)} tuples"


def triangle_query(edges):
    """
    q(x,y,z) :- R(x,y), R(y,z), R(x,z)

    The same edge relation is used three times (a self-join), with different
    variables in each position.
    """
    return [
        BinaryRelation(edges, "R1", "x", "y"),
        BinaryRelation(edges, "R2", "y", "z"),
        BinaryRelation(edges, "R3", "x", "z"),
    ]


def four_cycle_query(edges):
    """q(x,y,z,w) :- R(x,y), R(y,z), R(z,w), R(w,x)"""
    return [
        BinaryRelation(edges, "R1", "x", "y"),
        BinaryRelation(edges, "R2", "y", "z"),
        BinaryRelation(edges, "R3", "z", "w"),
        BinaryRelation(edges, "R4", "w", "x"),
    ]
