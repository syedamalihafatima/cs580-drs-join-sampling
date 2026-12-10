"""
E9/E10: preprocessing costs, and timing measurements repeated properly.

    python3 -u run_timing.py

Two things the earlier scripts did not do carefully enough:

  Part A  Preprocessing. The paper's guarantee assumes indexed access, so the
          cost of building that index belongs in the report. We measure the LP
          and the index build separately, and the index memory.

  Part B  Timings. Earlier timings were single runs measured with time.time().
          Here each measurement is the MEDIAN OF 5 runs taken with
          time.perf_counter(), which is the right clock for short intervals,
          after one warm-up run.

Takes about three minutes. Reads any .txt graphs in data/ for the real-graph
rows; if there are none it just reports the synthetic results.
"""

import csv
import glob
import os
import random
import statistics
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RESULTS = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
os.makedirs(RESULTS, exist_ok=True)

import graphs
import exact
import baselines
from index import triangle_query
from cover import fractional_edge_cover
from drs import Query, sample, estimate_out

REPS = 5


def median_time(fn, reps=REPS, warmup=True):
    """Median of `reps` timings, in seconds, after one warm-up call."""
    if warmup:
        fn()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def banner(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


# ===========================================================================
banner("PART A  Preprocessing costs")
# ===========================================================================
# The LP depends only on the query, not on the data, so we time it on its own.
atom_vars = [("x", "y"), ("y", "z"), ("x", "z")]
lp_time = median_time(lambda: fractional_edge_cover(atom_vars), reps=9)
print(f"  fractional edge cover LP (triangle, query-only): {1000*lp_time:.2f} ms")

rows_a = []
print(f"\n  {'dataset':<22} {'IN':>9} {'index build (s)':>16} {'index memory (MB)':>19}")

targets = [("synthetic IN=2000", graphs.gen_core_padding(2000, 666, seed=6)),
           ("synthetic IN=8000", graphs.gen_core_padding(8000, 2666, seed=6)),
           ("synthetic IN=32000", graphs.gen_core_padding(32000, 10666, seed=6))]

for path in sorted(glob.glob(os.path.join(DATA, "*.txt"))):
    targets.append((os.path.basename(path), graphs.load_edge_list(path)))

for name, g in targets:
    t_index = median_time(lambda: Query(triangle_query(g), var_order=["x", "y", "z"]), reps=3)
    tracemalloc.start()
    q = Query(triangle_query(g), var_order=["x", "y", "z"])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del q
    rows_a.append([name, len(g), f"{t_index:.4f}", f"{peak/1e6:.1f}", f"{1000*lp_time:.2f}"])
    print(f"  {name:<22} {len(g):>9,} {t_index:>16.4f} {peak/1e6:>19.1f}")

with open(os.path.join(RESULTS, "e9_preprocessing.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dataset", "IN", "index_build_seconds", "index_memory_MB", "lp_milliseconds"])
    w.writerows(rows_a)
print("     saved results/e9_preprocessing.csv")


# ===========================================================================
banner("PART B  Estimating OUT: exact vs DRS, median of 5 runs")
# ===========================================================================
rows_b = []
print(f"  {'IN':>7} {'OUT':>10} {'exact (s)':>12} {'DRS estimate (s)':>18}")
for IN in [1000, 2000, 4000, 8000, 16000]:
    g = graphs.gen_core_padding(IN, max(60, IN // 3), seed=6)
    true_out = exact.count_triangles(g)
    t_exact = median_time(lambda: exact.count_triangles(g))

    q = Query(triangle_query(g), var_order=["x", "y", "z"])
    seeds = iter(range(9, 100))
    t_est = median_time(lambda: estimate_out(q, c=1000, rng=random.Random(next(seeds))))

    rows_b.append([IN, true_out, f"{t_exact:.5f}", f"{t_est:.4f}"])
    print(f"  {IN:>7,} {true_out:>10,} {t_exact:>12.5f} {t_est:>18.4f}")

with open(os.path.join(RESULTS, "e10a_estimate_timing.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["IN", "true_OUT", "exact_seconds_median", "drs_estimate_seconds_median"])
    w.writerows(rows_b)
print("     saved results/e10a_estimate_timing.csv")


# ===========================================================================
banner("PART C  Drawing 100 samples: materialise vs DRS, median of 5 runs")
# ===========================================================================
rows_c = []
print(f"  {'IN':>7} {'OUT':>10} {'materialise (s)':>17} {'DRS (s)':>10} "
      f"{'output MB':>11} {'index MB':>10}")
for IN in [2000, 4000, 8000, 16000, 32000]:
    g = graphs.gen_core_padding(IN, max(60, IN // 3), seed=6)

    def do_mat():
        answers = exact.list_triangles(g)
        r = random.Random(3)
        for _ in range(100):
            baselines.materialise_then_sample(answers, r)

    q = Query(triangle_query(g), var_order=["x", "y", "z"])

    def do_drs():
        r = random.Random(2)
        for _ in range(100):
            sample(q, r)

    t_mat = median_time(do_mat)
    t_drs = median_time(do_drs)

    tracemalloc.start()
    answers = exact.list_triangles(g)
    out = len(answers)
    _, peak_out = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del answers

    tracemalloc.start()
    qm = Query(triangle_query(g), var_order=["x", "y", "z"])
    rm = random.Random(2)
    for _ in range(100):
        sample(qm, rm)
    _, peak_idx = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del qm

    rows_c.append([IN, out, f"{t_mat:.4f}", f"{t_drs:.4f}",
                   f"{peak_out/1e6:.1f}", f"{peak_idx/1e6:.1f}"])
    print(f"  {IN:>7,} {out:>10,} {t_mat:>17.4f} {t_drs:>10.4f} "
          f"{peak_out/1e6:>11.1f} {peak_idx/1e6:>10.1f}")

with open(os.path.join(RESULTS, "e10b_sampling_timing.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["IN", "OUT", "materialise_seconds_median", "drs_seconds_median",
                "join_output_MB", "drs_index_MB"])
    w.writerows(rows_c)
print("     saved results/e10b_sampling_timing.csv")

print("\nDone. These numbers replace the single-run timings in E5a and E5b.")
