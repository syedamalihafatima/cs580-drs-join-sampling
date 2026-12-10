# Results

Each experiment writes a CSV here, and the figures used in the report as PNG.
Which file backs which section of `report/CS580_Final_Report.pdf`:

| file | report section | produced by |
|------|----------------|-------------|
| `e1_uniformity.csv` / `.png` | 7.1, Figure 1 | `run_experiments.py` |
| `e2_trials_vs_agm_out.csv` / `.png` | 7.2, Figure 2 | `run_experiments.py` |
| `e3_scaling.csv` / `.png` | 7.3, Figure 3 | `run_experiments.py` |
| `e4_accuracy.csv` / `.png` | 7.4, Figure 4 | `run_experiments.py` |
| `e10a_estimate_timing.csv` | **7.5** | `run_timing.py` |
| `e10b_sampling_timing.csv` | **7.6**, Figure 5 | `run_timing.py` |
| `e6_skew.csv` / `.png` | 7.7, Figure 6 | `run_experiments.py` |
| `e8_four_cycle.csv` / `.png` | 7.8, Figure 7 | `run_four_cycle.py` |
| `e7_real_graphs.csv` | 7.9 | `run_real_data.py` |
| `e9_preprocessing.csv` | 7.10 | `run_timing.py` |

## A note on E5a / E5b

`e5a_estimate_vs_exact.csv` and `e5b_sampling_vs_materialise.csv` are the
**single-run** versions of the two timing comparisons, written by
`run_experiments.py`. They were superseded by `run_timing.py`, which repeats
each measurement five times and reports the median using
`time.perf_counter()`. Sections 7.5 and 7.6 of the report use the median
figures, so the tables there correspond to `e10a_` and `e10b_`, not to the
`e5` files. The `e5` files are kept because the scripts still produce them.

## Reproducibility

Every script seeds its own random number generator, so OUT, trial counts,
estimates, ratios and error percentages reproduce exactly on any machine.
Wall-clock seconds do not: they depend on the hardware and vary by roughly
10-20% between runs on the same machine, which is why the trial counts rather
than the timings are the implementation-independent measure (Section 7.5).
The numbers quoted in the report were measured on an Apple silicon MacBook Pro.

`data/` is empty in the repository. `e7_real_graphs.csv` and the two real-graph
rows of `e9_preprocessing.csv` require the SNAP graphs; see `data/README.md`.
