"""
E8: does the cost model hold for a SECOND query shape?

    python3 run_four_cycle.py

Everything else in this project uses the triangle. The triangle is one query,
and a cost model that only ever gets tested on one query has not really been
tested. So here we repeat the main experiment on the 4-cycle

    q(x,y,z,w) :- R(x,y), R(y,z), R(z,w), R(w,x)

which is a different shape with different constants:

                    triangle        4-cycle
    rho*            3/2             2
    AGM             IN^1.5          IN^2
    prodE           2x2x2 = 8       2x2x2x2 = 16
    prediction      8 x AGM/OUT     16 x AGM/OUT

If the measured trials per sample follow 16 x AGM/OUT here, the cost model is
not an accident of the triangle.

Takes about a minute.
"""

import csv
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import graphs
import exact
from index import four_cycle_query
from drs import Query, estimate_out

IN = 4000
C_SUCCESSES = 400
core_sizes = [900, 1100, 1300, 1500]

print("=" * 70)
print("E8  The cost model on the 4-cycle query")
print("=" * 70)
print(f"  IN = {IN} edges for every point, so AGM = IN^2 = {IN**2:,}")
print(f"  {'OUT':>9} {'AGM/OUT':>10} {'measured':>10} {'predicted':>10} {'ratio':>7} {'est err':>9}")

rows = []
for mc in core_sizes:
    g = graphs.gen_core_padding(IN, mc, core_n=70, seed=8)
    out = exact.count_four_cycles(g)
    if out == 0:
        continue
    q = Query(four_cycle_query(g), var_order=["x", "y", "z", "w"])

    t0 = time.time()
    est, trials, succ = estimate_out(q, c=C_SUCCESSES, rng=random.Random(4))
    secs = time.time() - t0

    measured = trials / succ
    predicted = q.expected_trials(out)
    err = abs(est - out) / out
    rows.append([mc, len(g), out, f"{q.agm_total/out:.1f}", f"{measured:.1f}",
                 f"{predicted:.1f}", f"{measured/predicted:.3f}", f"{100*err:.2f}",
                 f"{secs:.1f}"])
    print(f"  {out:9d} {q.agm_total/out:10.1f} {measured:10.1f} {predicted:10.1f} "
          f"{measured/predicted:7.3f} {100*err:8.2f}%")

q0 = Query(four_cycle_query(graphs.gen_core_padding(IN, core_sizes[0], core_n=70, seed=8)),
           var_order=["x", "y", "z", "w"])
print(f"\n  rho* = {q0.rho_star:.2f} (2 for the 4-cycle), prodE = {q0.prodE} (16)")

path = os.path.join(RESULTS, "e8_four_cycle.csv")
with open(path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["core_edges", "IN", "OUT", "AGM_over_OUT", "measured_trials_per_sample",
                "predicted_trials_per_sample", "measured_over_predicted",
                "estimate_error_pct", "seconds"])
    w.writerows(rows)
print(f"     saved results/e8_four_cycle.csv")

xs = [float(r[3]) for r in rows]
ys = [float(r[4]) for r in rows]
plt.figure(figsize=(6.5, 4.5))
plt.plot(xs, ys, "o-", lw=2, ms=7, label="measured")
plt.plot(xs, [16 * x for x in xs], "k--", lw=1.6, label="theory:  16 x AGM/OUT")
plt.xlabel("AGM / OUT")
plt.ylabel("trials per accepted sample")
plt.title(f"4-cycle query: cost follows AGM/OUT  (IN = {IN} fixed)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS, "e8_four_cycle.png"), dpi=160)
plt.close()
print("     saved results/e8_four_cycle.png")
