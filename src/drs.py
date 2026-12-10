"""
DRS: degree-based rejection sampling.

This is the algorithm of Kim, Ha, Fletcher and Han (PODS 2023), Section 5.4.

One trial works like this. We bind the query variables one at a time, in a
fixed order. To bind variable v:

  1. E_I = the atoms that contain v. Pick one of them, F*, uniformly at random.
  2. Sample a tuple uniformly from R_{F*} semijoin s, and read v's value off it.
  3. For every atom F in E_I compute the relative degree
         rdeg_F = |R_F semijoin (s + v=val)| / |R_F semijoin s|
  4. If F* is not an atom with the largest rdeg, REJECT the whole trial.
  5. Otherwise keep the value with probability
         p = AGM(H_{s+v=val}) / ( m * rdeg_{F*} * AGM(H_s) )
     where m is how many atoms tie for the largest rdeg. (Lemma 2 of the paper
     guarantees p <= 1. The division by m is what keeps the samples uniform
     when there is a tie; without it the sampler is biased.)
     If the coin says no, REJECT the trial.

If every variable gets bound, the trial SUCCEEDS and the result is a uniform
random answer of the query. Otherwise the trial produced nothing and we try
again.

Why this gives uniform samples: the paper shows every answer ends up with the
same probability

    P(s) = (1 / AGM(H)) * product over steps of (1 / |E_I|)

Calling the product of the |E_I| values "prodE", each trial therefore succeeds
with probability OUT / (AGM * prodE), which gives the expected trial count

    E[trials per sample] = prodE * AGM / OUT

For the triangle prodE = 2*2*2 = 8, so we expect 8 * AGM/OUT trials. That
number is what our main experiment measures.
"""

import math

from cover import fractional_edge_cover, agm, agm_ratio


class Query:
    """A join query plus everything DRS needs to sample from it."""

    def __init__(self, relations, var_order=None, name="query"):
        self.name = name
        self.relations = relations

        atom_vars = [R.variables() for R in relations]
        self.weights, self.rho_star = fractional_edge_cover(atom_vars)

        all_vars = sorted({v for atom in atom_vars for v in atom})
        self.var_order = list(var_order) if var_order else all_vars
        assert set(self.var_order) == set(all_vars), "var_order must list every variable"

        # E_I for each variable: which atoms contain it
        self.atoms_of = {
            v: [i for i, R in enumerate(relations) if v in R.variables()]
            for v in self.var_order
        }

        # prodE = product of |E_I| over the steps; needed by the estimator
        self.prodE = 1
        for v in self.var_order:
            self.prodE *= len(self.atoms_of[v])

        self.agm_total = agm(relations, self.weights, {})

    def expected_trials(self, out):
        """What the theory predicts: prodE * AGM / OUT."""
        if out <= 0:
            return math.inf
        return self.prodE * self.agm_total / out

    def __repr__(self):
        return (f"Query({self.name}, rho*={self.rho_star:.3f}, "
                f"AGM={self.agm_total:.1f}, prodE={self.prodE})")


def one_trial(q, rng):
    """
    Run a single DRS trial.

    Returns the answer as a dict {variable: value} if the trial succeeded,
    or None if it was rejected at some point.
    """
    binding = {}

    for v in q.var_order:
        atoms = q.atoms_of[v]

        # --- step 1: pick F* uniformly among the atoms containing v
        star = atoms[rng.randrange(len(atoms))]
        R_star = q.relations[star]

        # --- step 2: sample a tuple from R_star semijoin s, read v off it
        t = R_star.sample_tuple(binding, rng)
        if t is None:
            return None
        value = t[0] if R_star.var_a == v else t[1]

        # --- steps 3 and 5: AGM ratio and the relative degrees
        ratio, rdegs = agm_ratio(q.relations, q.weights, binding, v, value)
        if ratio == 0.0 or not rdegs:
            return None

        # --- step 4: F* must attain the largest relative degree
        best = max(rdegs.values())
        if rdegs[star] < best:
            return None
        m = sum(1 for rd in rdegs.values() if rd == best)   # how many tie

        # --- step 5: the keeping coin
        p = ratio / (m * rdegs[star])
        if p < 1.0 and rng.random() >= p:
            return None

        binding[v] = value

    # safety net: every atom must really contain its tuple
    for R in q.relations:
        if not R.exists(binding[R.var_a], binding[R.var_b]):
            return None

    return binding


def sample(q, rng, max_trials=10_000_000):
    """
    Keep trying until one trial succeeds.

    Returns (answer, trials_used). answer is None if we hit max_trials, which
    is what happens when the query has no answers at all.
    """
    for i in range(1, max_trials + 1):
        got = one_trial(q, rng)
        if got is not None:
            return got, i
    return None, max_trials


def sample_many(q, n, rng, max_trials=10_000_000):
    """Draw n samples. Returns (list of answers, total trials used)."""
    out, total = [], 0
    for _ in range(n):
        got, used = sample(q, rng, max_trials)
        total += used
        if got is None:
            break
        out.append(got)
    return out, total


def estimate_out(q, c, rng, max_trials=10_000_000):
    """
    The repeat-until-c-successes estimator.

    Each trial succeeds with probability OUT / (prodE * AGM), so after T trials
    producing c successes,

        OUT_hat = c * prodE * AGM / T

    The trial cap matters: without it, a query with no answers at all would
    loop forever. If we hit the cap we return 0.0, which is the right answer
    in that case.

    Returns (estimate, trials_used, successes).
    """
    successes = 0
    trials = 0
    while successes < c and trials < max_trials:
        trials += 1
        if one_trial(q, rng) is not None:
            successes += 1

    if successes == 0:
        return 0.0, trials, 0
    return successes * q.prodE * q.agm_total / trials, trials, successes
