"""
STEP 1 of the project: prove the code is correct.

    python3 run_tests.py

Every check compares our fast code against something slow and obviously right,
or against a number the theory tells us in advance. Nothing in the experiments
means anything until this prints ALL CHECKS PASSED.

Takes about a minute.
"""

import os
import random
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import graphs
import exact
from index import BinaryRelation, triangle_query
from drs import Query, one_trial, sample, estimate_out
from scipy.stats import chisquare

ok = True


def check(name, condition, detail=""):
    global ok
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}  {detail}")
    if not condition:
        ok = False


print("=" * 70)
print("PART A: the foundation (graphs, index, exact evaluation)")
print("=" * 70)

print("\nA1. GenericJoin finds the same triangles as brute force")
for seed in range(3):
    g = graphs.gen_er(n=40, m=200, seed=seed)
    check(f"seed {seed}",
          sorted(exact.list_triangles(g)) == sorted(exact.triangles_brute_force(g)),
          f"({len(exact.list_triangles(g))} triangles)")

print("\nA2. The index answers Degree / Exist / Sample correctly")
g = graphs.gen_er(n=30, m=150, seed=7)
R = BinaryRelation(g, "R", "x", "y")
rng = random.Random(0)
check("size", R.size() == len(g), f"({R.size()} tuples)")
check("degree, nothing bound", R.degree({}) == len(g))
check("degree, x bound", R.degree({"x": g[0][0]}) == sum(1 for (a, _) in g if a == g[0][0]))
check("exists, real tuple", R.exists(*g[0]))
check("exists, fake tuple", not R.exists(-1, -2))
check("sample returns real tuples", all(R.sample_tuple({}, rng) in R.pairs for _ in range(300)))
check("sample respects the binding",
      all(R.sample_tuple({"x": g[0][0]}, rng)[0] == g[0][0] for _ in range(200)))

print("\nA3. Yannakakis counting agrees with full enumeration (3-line join)")
for seed in range(3):
    rels = [graphs.gen_er(20, 60, seed=seed + 100 * i) for i in range(3)]
    check(f"seed {seed}",
          exact.line_join_count(rels) == len(exact.line_join_enumerate(rels)),
          f"({exact.line_join_count(rels)} answers)")

print("\nA4. The core+padding generator holds IN fixed while OUT changes")
rows = [(mc, graphs.gen_core_padding(3000, mc, core_n=80, seed=1)) for mc in (200, 400, 800, 1200, 1600)]
rows = [(mc, len(g), exact.count_triangles(g)) for mc, g in rows]
check("IN is the same everywhere", all(r[1] == 3000 for r in rows))
check("OUT grows with the core", all(rows[i][2] < rows[i + 1][2] for i in range(len(rows) - 1)))
print("     core edges |   IN | OUT")
for mc, n_in, out in rows:
    print(f"     {mc:10d} | {n_in:4d} | {out}")


print("\n" + "=" * 70)
print("PART B: DRS, the algorithm from the paper")
print("=" * 70)

edges = graphs.gen_er(n=25, m=120, seed=3)
truth = exact.list_triangles(edges)
truth_set = set(truth)
q = Query(triangle_query(edges), var_order=["x", "y", "z"], name="triangle")

print(f"\n  test graph: IN = {len(edges)} edges, OUT = {len(truth)} triangles")
print(f"  {q}")

print("\nB1. The LP gives the values theory predicts for the triangle")
check("rho* = 1.5", abs(q.rho_star - 1.5) < 1e-6, f"(got {q.rho_star:.4f})")
check("AGM = IN^1.5", abs(q.agm_total - len(edges) ** 1.5) < 1e-6, f"(got {q.agm_total:.1f})")
check("prodE = 8", q.prodE == 8, f"(got {q.prodE})")

print("\nB2. Every sample DRS returns is a real triangle")
rng = random.Random(1)
drawn = [one_trial(q, rng) for _ in range(5000)]
drawn = [(d["x"], d["y"], d["z"]) for d in drawn if d]
check("all samples are real answers", all(t in truth_set for t in drawn),
      f"({len(drawn)} successes in 5000 trials)")

print("\nB3. The samples are UNIFORM (this is the important one)")
N = 60000
rng = random.Random(42)
counts = Counter()
trials_used = 0
for _ in range(N):
    got, used = sample(q, rng)
    trials_used += used
    counts[(got["x"], got["y"], got["z"])] += 1
observed = [counts[t] for t in truth]
stat, pvalue = chisquare(observed, [N / len(truth)] * len(truth))
print(f"     {N} samples over {len(truth)} answers, expected {N/len(truth):.0f} each")
print(f"     observed between {min(observed)} and {max(observed)}, chi-square p = {pvalue:.4f}")
check("every answer appeared", len(counts) == len(truth))
check("uniform (p > 0.01)", pvalue > 0.01, "a low p would mean a biased sampler")

print("\nB4. Trials per sample match the formula prodE * AGM / OUT")
measured = trials_used / N
predicted = q.expected_trials(len(truth))
print(f"     measured  {measured:.2f}")
print(f"     predicted {predicted:.2f}")
check("within 10% of prediction", abs(measured - predicted) / predicted < 0.10,
      f"(off by {100*abs(measured-predicted)/predicted:.1f}%)")

print("\nB5. The OUT estimator is close to the truth")
errs = []
for run in range(5):
    est, trials, succ = estimate_out(q, c=2000, rng=random.Random(100 + run))
    errs.append(abs(est - len(truth)) / len(truth))
    print(f"     run {run}: estimate {est:8.1f}   true {len(truth)}   error {100*errs[-1]:5.2f}%")
check("mean error below 5%", sum(errs) / len(errs) < 0.05, f"(mean {100*sum(errs)/len(errs):.2f}%)")

print("\nB6. A query with no answers still terminates")
no_tri = [(i, i + 1000) for i in range(300)]
q_empty = Query(triangle_query(no_tri), var_order=["x", "y", "z"])
est, trials, succ = estimate_out(q_empty, c=10, rng=random.Random(0), max_trials=20000)
check("returns 0 at the trial cap", est == 0.0 and succ == 0, f"(stopped after {trials} trials)")

print("\n" + "=" * 70)
print("ALL CHECKS PASSED" if ok else "SOMETHING FAILED")
print("=" * 70)
sys.exit(0 if ok else 1)
