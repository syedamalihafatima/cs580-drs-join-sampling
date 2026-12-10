"""
STEP 3: run everything on REAL graphs.

    python3 run_real_data.py

It picks up every .txt file in data/ and, for each one, reports

  - the size of the graph and the AGM bound
  - the true number of triangles (exact GenericJoin) and how long it took
  - the DRS estimate of that number, its error and how long it took
  - trials per sample, measured and predicted
  - drawing 100 uniform samples: materialise-then-sample vs DRS, time and memory

Results go to results/e7_real_graphs.csv.

--------------------------------------------------------------------------
FIRST download the graphs. In Terminal:

    cd ~/Desktop/drs_project/data
    curl -O https://snap.stanford.edu/data/wiki-Vote.txt.gz
    curl -O https://snap.stanford.edu/data/soc-Epinions1.txt.gz
    gunzip *.gz
    cd ..

wiki-Vote is about 100k edges and runs in seconds. soc-Epinions1 is about 500k
edges and takes a couple of minutes. web-Google (5M edges) needs several GB of
memory in Python, so only try it if the others worked comfortably.
--------------------------------------------------------------------------
"""

import csv
import glob
import os
import random
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
DATA = os.path.join(HERE, "data")
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

import graphs
import exact
import baselines
from index import triangle_query
from drs import Query, sample, estimate_out

C_SUCCESSES = 1000          # samples used for the OUT estimate
N_SAMPLES = 100             # samples drawn in the materialise comparison

files = sorted(glob.glob(os.path.join(DATA, "*.txt")))
if not files:
    print("No .txt graphs found in data/.")
    print("Download them first — the instructions are at the top of this file.")
    sys.exit(1)

rows = []
for path in files:
    name = os.path.basename(path)
    print("\n" + "=" * 70)
    print(f"{name}")
    print("=" * 70)

    t0 = time.time()
    edges = graphs.load_edge_list(path)
    t_load = time.time() - t0
    vertices = len({v for e in edges for v in e})
    print(f"  loaded in {t_load:.1f}s: {len(edges):,} edges over {vertices:,} vertices")

    # ---------------- exact count
    t0 = time.time()
    true_out = exact.count_triangles(edges)
    t_exact = time.time() - t0
    print(f"  exact triangle count : {true_out:,}  ({t_exact:.2f}s)")

    if true_out == 0:
        print("  no triangles in this graph, skipping the sampling part")
        continue

    # ---------------- DRS
    t0 = time.time()
    q = Query(triangle_query(edges), var_order=["x", "y", "z"])
    t_index = time.time() - t0
    print(f"  index + LP built in {t_index:.2f}s   AGM = {q.agm_total:,.0f}   "
          f"AGM/OUT = {q.agm_total/true_out:,.1f}")

    t0 = time.time()
    est, trials, succ = estimate_out(q, c=C_SUCCESSES, rng=random.Random(1))
    t_est = time.time() - t0
    err = abs(est - true_out) / true_out
    measured_tps = trials / succ
    predicted_tps = q.expected_trials(true_out)
    print(f"  DRS estimate         : {est:,.0f}   error {100*err:.2f}%   ({t_est:.2f}s)")
    print(f"  trials per sample    : measured {measured_tps:,.1f}   "
          f"predicted {predicted_tps:,.1f}   ratio {measured_tps/predicted_tps:.3f}")

    # ---------------- drawing samples: materialise vs DRS
    # Timing and memory are measured in SEPARATE passes. tracemalloc slows
    # allocation-heavy code down a lot, so timing anything while it runs would
    # make that side look artificially slow.

    # --- timing, untraced
    t0 = time.time()
    all_answers = exact.list_triangles(edges)
    rngm = random.Random(3)
    for _ in range(N_SAMPLES):
        baselines.materialise_then_sample(all_answers, rngm)
    t_mat = time.time() - t0
    del all_answers

    rng = random.Random(2)
    t0 = time.time()
    for _ in range(N_SAMPLES):
        sample(q, rng)
    t_drs = time.time() - t0

    # --- memory, traced, both sides
    tracemalloc.start()
    traced = exact.list_triangles(edges)
    _, peak_mat = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del traced

    tracemalloc.start()
    q_mem = Query(triangle_query(edges), var_order=["x", "y", "z"])
    rng2 = random.Random(2)
    for _ in range(N_SAMPLES):
        sample(q_mem, rng2)
    _, peak_drs = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del q_mem

    print(f"  {N_SAMPLES} uniform samples:")
    print(f"      materialise then sample : {t_mat:7.3f}s   join output {peak_mat/1e6:8.1f} MB")
    print(f"      DRS                     : {t_drs:7.3f}s   index       {peak_drs/1e6:8.1f} MB")
    peak = peak_mat

    rows.append([name, len(edges), vertices, true_out, f"{q.agm_total:.0f}",
                 f"{q.agm_total/true_out:.1f}", f"{t_exact:.3f}", f"{est:.0f}",
                 f"{100*err:.2f}", f"{t_est:.3f}", f"{measured_tps:.1f}",
                 f"{predicted_tps:.1f}", f"{measured_tps/predicted_tps:.3f}",
                 f"{t_mat:.3f}", f"{peak_mat/1e6:.1f}", f"{t_drs:.3f}",
                 f"{peak_drs/1e6:.1f}"])

out_path = os.path.join(RESULTS, "e7_real_graphs.csv")
with open(out_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["graph", "IN_edges", "vertices", "true_OUT", "AGM", "AGM_over_OUT",
                "exact_seconds", "drs_estimate", "estimate_error_pct",
                "drs_estimate_seconds", "measured_trials_per_sample",
                "predicted_trials_per_sample", "measured_over_predicted",
                "materialise_100_seconds", "materialise_output_MB", "drs_100_seconds",
                "drs_index_MB"])
    w.writerows(rows)

print(f"\nsaved results/e7_real_graphs.csv  ({len(rows)} graphs)")
