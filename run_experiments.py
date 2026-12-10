"""
STEP 2 of the project: run the experiments that go in the report.

    python3 run_experiments.py

It runs six experiments, writes a .csv for each into results/, and draws a .png
plot for each. Takes a few minutes. Everything it prints is also saved, so you
can close the terminal afterwards and still have the numbers.

  E1  uniformity: DRS vs the naive sampler        (is DRS unbiased?)
  E2  trials per sample vs AGM/OUT                (THE MAIN EXPERIMENT)
  E3  scaling as the graph grows
  E4  estimate error vs number of samples
  E5  sampling vs exact computation
  E6  skew: DRS vs naive sampling
"""

import csv
import os
import random
import sys
import time
import tracemalloc
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "src"))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)

import matplotlib
matplotlib.use("Agg")                      # draw to files, not to a window
import matplotlib.pyplot as plt
from scipy.stats import chisquare

import graphs
import exact
import baselines
from index import triangle_query
from drs import Query, one_trial, sample, estimate_out


def save_csv(name, header, rows):
    path = os.path.join(RESULTS, name)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"     saved results/{name}")


def save_plot(name):
    path = os.path.join(RESULTS, name)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"     saved results/{name}")


def banner(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


t_start = time.time()

# ===========================================================================
banner("E1  Is DRS uniform, and is the naive sampler biased?")
# ===========================================================================
# Small graph so we can enumerate every triangle and count how often each one
# is sampled. DRS should pass a chi-square test for uniformity; the naive
# sampler should fail it, because it favours triangles whose middle vertex has
# a small out-degree.

edges = graphs.gen_er(n=25, m=120, seed=3)
truth = exact.list_triangles(edges)
q = Query(triangle_query(edges), var_order=["x", "y", "z"])
adj_list, adj_set = baselines.adjacency(edges)
N = 20000
SEEDS = [1, 2, 3, 4, 5]

# One chi-square test is luck; five independent ones tell you the truth. If a
# sampler is uniform its p-values are spread out over [0,1]; if it is biased
# they are all essentially zero.
rows = []
drs_ps, naive_ps = [], []
last_drs, last_naive = None, None
for sd in SEEDS:
    rng = random.Random(sd)
    drs_counts = Counter()
    for _ in range(N):
        got, _ = sample(q, rng)
        drs_counts[(got["x"], got["y"], got["z"])] += 1

    rng = random.Random(sd)
    naive_counts = Counter()
    naive_attempts = 0
    while sum(naive_counts.values()) < N:
        naive_attempts += 1
        t = baselines.naive_triangle_sample(edges, adj_list, adj_set, rng)
        if t is not None:
            naive_counts[t] += 1

    exp = [N / len(truth)] * len(truth)
    _, p_drs = chisquare([drs_counts[t] for t in truth], exp)
    _, p_naive = chisquare([naive_counts[t] for t in truth], exp)
    drs_ps.append(p_drs)
    naive_ps.append(p_naive)
    rows.append([sd, f"{p_drs:.4g}", f"{p_naive:.4g}", f"{naive_attempts/N:.2f}"])
    last_drs, last_naive = drs_counts, naive_counts
    print(f"  seed {sd}: DRS p = {p_drs:8.4f}   naive p = {p_naive:.3g}")

n_drs_ok = sum(1 for p in drs_ps if p > 0.01)
n_naive_ok = sum(1 for p in naive_ps if p > 0.01)
print(f"\n  DRS passed the uniformity test in {n_drs_ok} of {len(SEEDS)} runs")
print(f"  naive passed in {n_naive_ok} of {len(SEEDS)} runs")

save_csv("e1_uniformity.csv",
         ["seed", "drs_chi2_p", "naive_chi2_p", "naive_attempts_per_sample"], rows)

ordered = sorted(truth, key=lambda t: -last_drs[t])
plt.figure(figsize=(9, 4))
plt.plot([last_drs[t] for t in ordered], label=f"DRS (p={drs_ps[-1]:.3f})", lw=1.5)
plt.plot([last_naive[t] for t in ordered], label=f"naive (p={naive_ps[-1]:.1e})", lw=1.5)
plt.axhline(N / len(truth), color="k", ls="--", lw=1, label="uniform level")
plt.xlabel("triangle (sorted by DRS frequency)")
plt.ylabel(f"times sampled out of {N}")
plt.title("E1: DRS is uniform, the naive sampler is not")
plt.legend()
save_plot("e1_uniformity.png")


# ===========================================================================
banner("E2  MAIN EXPERIMENT: trials per sample vs AGM/OUT")
# ===========================================================================
# IN and the AGM bound are held fixed; only OUT changes. Theory says the
# expected number of trials per accepted sample is prodE * AGM / OUT, which
# for the triangle is 8 * AGM / OUT. If the measured points sit on that line,
# the paper's claim is confirmed.

IN = 1500
C_SUCCESSES = 400
core_sizes = [350, 450, 600, 800, 1000, 1200]

rows = []
print(f"  IN = {IN} edges (so AGM = IN^1.5 = {IN**1.5:,.0f}) for every point")
print(f"  {'core':>6} {'OUT':>7} {'AGM/OUT':>10} {'measured':>10} {'predicted':>10} {'ratio':>7}")
for mc in core_sizes:
    g = graphs.gen_core_padding(IN, mc, core_n=80, seed=1)
    out = exact.count_triangles(g)
    if out == 0:
        continue
    qq = Query(triangle_query(g), var_order=["x", "y", "z"])
    rng = random.Random(11)
    t0 = time.time()
    _, trials, succ = estimate_out(qq, c=C_SUCCESSES, rng=rng)
    secs = time.time() - t0
    measured = trials / succ
    predicted = qq.expected_trials(out)
    ratio = measured / predicted
    agm_over_out = qq.agm_total / out
    rows.append([mc, len(g), out, f"{agm_over_out:.2f}", f"{measured:.1f}",
                 f"{predicted:.1f}", f"{ratio:.3f}", f"{secs:.2f}"])
    print(f"  {mc:6d} {out:7d} {agm_over_out:10.2f} {measured:10.1f} {predicted:10.1f} {ratio:7.3f}")

save_csv("e2_trials_vs_agm_out.csv",
         ["core_edges", "IN", "OUT", "AGM_over_OUT", "measured_trials_per_sample",
          "predicted_trials_per_sample", "measured_over_predicted", "seconds"], rows)

xs = [float(r[3]) for r in rows]
ys = [float(r[4]) for r in rows]
plt.figure(figsize=(7, 5))
plt.plot(xs, ys, "o-", label="measured")
plt.plot(xs, [8 * x for x in xs], "k--", label="theory: 8 x AGM/OUT")
plt.xlabel("AGM / OUT")
plt.ylabel("trials per accepted sample")
plt.title(f"E2: DRS cost follows AGM/OUT  (IN = {IN} fixed)")
plt.legend()
plt.grid(alpha=0.3)
save_plot("e2_trials_vs_agm_out.png")


# ===========================================================================
banner("E3  Scaling: what happens as the graph grows")
# ===========================================================================
rows = []
print(f"  {'IN':>7} {'OUT':>9} {'ms/sample':>11} {'trials/sample':>14}")
for IN3 in [500, 1000, 2000, 4000, 8000]:
    g = graphs.gen_core_padding(IN3, max(50, IN3 // 3), core_n=80, seed=2)
    out = exact.count_triangles(g)
    qq = Query(triangle_query(g), var_order=["x", "y", "z"])
    rng = random.Random(5)
    t0 = time.time()
    _, trials, succ = estimate_out(qq, c=300, rng=rng)
    secs = time.time() - t0
    ms = 1000 * secs / succ
    rows.append([IN3, out, f"{ms:.3f}", f"{trials/succ:.1f}", f"{qq.agm_total:.0f}"])
    print(f"  {IN3:7d} {out:9d} {ms:11.3f} {trials/succ:14.1f}")

save_csv("e3_scaling.csv", ["IN", "OUT", "ms_per_sample", "trials_per_sample", "AGM"], rows)

plt.figure(figsize=(7, 5))
plt.plot([r[0] for r in rows], [float(r[2]) for r in rows], "o-")
plt.xlabel("IN (edges)")
plt.ylabel("milliseconds per sample")
plt.title("E3: cost per sample as the input grows")
plt.grid(alpha=0.3)
save_plot("e3_scaling.png")


# ===========================================================================
banner("E4  Accuracy: estimate error vs number of samples")
# ===========================================================================
# Theory says the relative error should shrink like 1 / sqrt(c).
g = graphs.gen_core_padding(2000, 700, core_n=80, seed=4)
true_out = exact.count_triangles(g)
q4 = Query(triangle_query(g), var_order=["x", "y", "z"])
print(f"  graph: IN = {len(g)}, true OUT = {true_out}")

rows = []
REPEATS = 10
print(f"  {'c':>6} {'mean error %':>14} {'sd %':>10} {'1/sqrt(c) %':>13}")
for c in [10, 30, 100, 300, 1000, 2000]:
    errs = []
    for r in range(REPEATS):
        est, _, _ = estimate_out(q4, c=c, rng=random.Random(1000 + r))
        errs.append(abs(est - true_out) / true_out)
    mean_err = sum(errs) / len(errs)
    sd = (sum((e - mean_err) ** 2 for e in errs) / (len(errs) - 1)) ** 0.5
    rows.append([c, f"{100*mean_err:.3f}", f"{100*sd:.3f}", f"{100/ (c ** 0.5):.3f}"])
    print(f"  {c:6d} {100*mean_err:14.3f} {100*sd:10.3f} {100/(c**0.5):13.3f}")

save_csv("e4_accuracy.csv",
         ["c_successes", "mean_relative_error_pct", "sd_relative_error_pct",
          "one_over_sqrt_c_pct"], rows)

plt.figure(figsize=(7, 5))
plt.errorbar([r[0] for r in rows], [float(r[1]) for r in rows],
             yerr=[float(r[2]) for r in rows], fmt="o-", capsize=4, label="measured error")
plt.xscale("log"); plt.yscale("log")
plt.loglog([r[0] for r in rows], [float(r[3]) for r in rows], "k--", label="1/sqrt(c)")
plt.xlabel("samples collected (c)")
plt.ylabel("mean relative error (%)")
plt.title("E4: estimate accuracy improves like 1/sqrt(c)")
plt.legend()
plt.grid(alpha=0.3, which="both")
save_plot("e4_accuracy.png")


# ===========================================================================
banner("E5  Sampling vs exact computation")
# ===========================================================================
# Two different questions, with two different answers.
#
# (a) "How many answers are there?"  Exact counting is very fast here, because
#     GenericJoin for the triangle is a tight loop. DRS has to pay Python
#     overhead on every trial. We report this honestly: at our sizes exact
#     counting wins for counting.
#
# (b) "Give me some random answers."  Now materialising means building and
#     storing the whole output, which costs time AND memory proportional to
#     OUT. DRS never does that, and gets FASTER as OUT grows. This is where
#     the algorithm earns its keep.

print("\n  (a) estimating OUT: exact counting vs DRS")
rows_a = []
print(f"  {'IN':>7} {'OUT':>10} {'exact (s)':>11} {'DRS est (s)':>13} {'error %':>9}")
for IN5 in [1000, 2000, 4000, 8000, 16000]:
    g = graphs.gen_core_padding(IN5, max(60, IN5 // 3), seed=6)
    t0 = time.time()
    true_out = exact.count_triangles(g)
    t_exact = time.time() - t0

    q5 = Query(triangle_query(g), var_order=["x", "y", "z"])
    t0 = time.time()
    est, _, _ = estimate_out(q5, c=1000, rng=random.Random(9))
    t_est = time.time() - t0

    err = abs(est - true_out) / true_out if true_out else 0
    rows_a.append([IN5, true_out, f"{t_exact:.4f}", f"{t_est:.4f}", f"{100*err:.2f}"])
    print(f"  {IN5:7d} {true_out:10d} {t_exact:11.4f} {t_est:13.4f} {100*err:9.2f}")

save_csv("e5a_estimate_vs_exact.csv",
         ["IN", "true_OUT", "exact_seconds", "drs_estimate_seconds", "estimate_error_pct"],
         rows_a)

print("\n  (b) drawing 100 uniform samples: materialise-then-sample vs DRS")
rows_b = []
print(f"  {'IN':>7} {'OUT':>10} {'materialise (s)':>17} {'output MB':>13} {'DRS (s)':>9} {'index MB':>11}")
for IN5 in [2000, 4000, 8000, 16000, 32000]:
    g = graphs.gen_core_padding(IN5, max(60, IN5 // 3), seed=6)

    # timing pass, untraced
    t0 = time.time()
    all_answers = exact.list_triangles(g)
    rngm = random.Random(3)
    for _ in range(100):
        baselines.materialise_then_sample(all_answers, rngm)
    t_mat = time.time() - t0
    out = len(all_answers)
    del all_answers

    # separate memory pass, traced
    tracemalloc.start()
    traced = exact.list_triangles(g)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del traced

    # timing pass, untraced (tracemalloc slows allocation-heavy loops a lot)
    q5 = Query(triangle_query(g), var_order=["x", "y", "z"])
    rng = random.Random(2)
    t0 = time.time()
    for _ in range(100):
        sample(q5, rng)
    t_drs = time.time() - t0

    # separate memory pass, traced
    tracemalloc.start()
    q5m = Query(triangle_query(g), var_order=["x", "y", "z"])
    rngm2 = random.Random(2)
    for _ in range(100):
        sample(q5m, rngm2)
    _, peak_drs = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del q5m

    rows_b.append([IN5, out, f"{t_mat:.3f}", f"{peak/1e6:.1f}", f"{t_drs:.3f}",
                   f"{peak_drs/1e6:.1f}"])
    print(f"  {IN5:7d} {out:10d} {t_mat:17.3f} {peak/1e6:13.1f} {t_drs:9.3f} {peak_drs/1e6:11.1f}")

save_csv("e5b_sampling_vs_materialise.csv",
         ["IN", "OUT", "materialise_100_samples_seconds", "materialise_output_MB",
          "drs_100_samples_seconds", "drs_index_MB"], rows_b)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
ax1.plot([r[0] for r in rows_b], [float(r[2]) for r in rows_b], "o-", label="materialise then sample")
ax1.plot([r[0] for r in rows_b], [float(r[4]) for r in rows_b], "s-", label="DRS")
ax1.set_xlabel("IN (edges)")
ax1.set_ylabel("seconds for 100 samples")
ax1.set_title("time")
ax1.legend()
ax1.grid(alpha=0.3)
ax2.plot([r[0] for r in rows_b], [float(r[3]) for r in rows_b], "o-", label="materialise: join output")
ax2.plot([r[0] for r in rows_b], [float(r[5]) for r in rows_b], "s-", label="DRS: index only")
ax2.set_xlabel("IN (edges)")
ax2.set_ylabel("peak memory (MB)")
ax2.set_title("memory")
ax2.legend()
ax2.grid(alpha=0.3)
plt.suptitle("E5b: drawing 100 uniform samples")
save_plot("e5b_sampling_vs_materialise.png")


# ===========================================================================
banner("E6  Skew: DRS vs the naive sampler")
# ===========================================================================
rows = []
print(f"  {'alpha':>6} {'OUT':>8} {'DRS meas':>14} {'predicted':>12} {'ratio':>7} {'naive':>14}")
for alpha in [0.0, 0.4, 0.8, 1.0, 1.2]:
    g = graphs.gen_zipf(n=400, m=3000, alpha=alpha, seed=3) if alpha > 0 else graphs.gen_er(400, 3000, seed=3)
    out = exact.count_triangles(g)
    if out == 0:
        print(f"  {alpha:6.1f} {out:8d}   (no triangles, skipped)")
        continue

    q6 = Query(triangle_query(g), var_order=["x", "y", "z"])
    _, trials, succ = estimate_out(q6, c=1000, rng=random.Random(13))
    drs_tps = trials / succ
    pred_tps = q6.expected_trials(out)

    adj_list, adj_set = baselines.adjacency(g)
    rng = random.Random(13)
    got = attempts = 0
    while got < 200 and attempts < 2_000_000:
        attempts += 1
        if baselines.naive_triangle_sample(g, adj_list, adj_set, rng):
            got += 1
    naive_tps = attempts / max(got, 1)

    rows.append([alpha, out, f"{drs_tps:.1f}", f"{pred_tps:.1f}",
                 f"{drs_tps/pred_tps:.3f}", f"{naive_tps:.1f}"])
    print(f"  {alpha:6.1f} {out:8d} {drs_tps:14.1f} {pred_tps:12.1f} "
          f"{drs_tps/pred_tps:7.3f} {naive_tps:14.1f}")

save_csv("e6_skew.csv", ["zipf_alpha", "OUT", "drs_trials_per_sample",
                         "predicted_trials_per_sample", "measured_over_predicted",
                         "naive_attempts_per_sample"], rows)

plt.figure(figsize=(7, 5))
plt.plot([r[0] for r in rows], [float(r[2]) for r in rows], "o-", label="DRS (uniform)")
plt.plot([r[0] for r in rows], [float(r[5]) for r in rows], "s-", label="naive (biased)")
plt.yscale("log")
plt.xlabel("Zipf skew parameter alpha")
plt.ylabel("attempts per accepted sample")
plt.title("E6: effect of skew")
plt.legend()
plt.grid(alpha=0.3, which="both")
save_plot("e6_skew.png")


print("\n" + "=" * 70)
print(f"DONE in {time.time() - t_start:.0f} seconds.")
print("All numbers are in results/*.csv and all plots in results/*.png")
print("=" * 70)
