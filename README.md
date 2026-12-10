# Uniform Sampling over Joins: An Empirical Study of Degree-Based Rejection Sampling

CS580 — Query Processing on Database Systems, University of Illinois Chicago
Final project, Option (iii). December 2026.

**Maliha Syeda** ([@syedamalihafatima](https://github.com/syedamalihafatima)) ·
**Swathi Mohan Kumar** ([@Swathi245786](https://github.com/Swathi245786))

An implementation and empirical evaluation of **DRS (degree-based rejection
sampling)** from K. Kim, J. Ha, G. Fletcher and W.-S. Han, *"Guaranteeing the
Õ(AGM/OUT) Runtime for Uniform Sampling and Size Estimation over Joins"*,
PODS 2023 ([DOI 10.1145/3584372.3588676](https://doi.org/10.1145/3584372.3588676),
[arXiv:2304.00715](https://arxiv.org/abs/2304.00715)).

The paper is theoretical and contains no experimental section, and we could not
locate a public implementation. Our contribution is an implementation together
with an empirical evaluation of the behaviour the paper predicts.

The full write-up is in [`CS580_project report .pdf`](CS580_project%20report%20.pdf).

## What DRS does

DRS returns a **uniformly random answer** of a join query without materialising
the join. It binds the query variables one at a time; at each step it picks an
atom containing the variable, samples a tuple from it, and then either rejects
the trial or keeps the value with a probability derived from the relative
degrees and the AGM bound of the residual query. Every answer ends up with the
same probability

```
P(answer) = 1 / ( AGM(H) x prodE ),      prodE = product of |E_I| over the steps
```

so each trial succeeds with probability `OUT / (prodE x AGM)` and the expected
cost is

```
E[trials per accepted sample] = prodE x AGM / OUT
```

For the triangle query `prodE = 8`; for the 4-cycle `prodE = 16`. Measuring
that prediction against reality is what this repository does.

## Headline result

Across a fifty-fold range of AGM/OUT the measured trial count stayed within
10% of the prediction. On soc-Epinions1 (508,837 edges, 3,586,405 triangle-join
answers) the prediction was 809.7 trials per sample and the measurement 814.6,
a deviation of 0.6%. Uniformity was not rejected in any of five chi-square
tests for DRS, and was rejected in all five for a naive random-walk sampler.

## Layout

```
src/graphs.py        graph loading and the three generators (ER, Zipf, core+padding)
src/index.py         BinaryRelation: Degree / Access / Exist / Sample in O(1)
src/cover.py         fractional edge cover LP, the AGM bound and the AGM ratio
src/drs.py           the DRS sampler and the OUT estimator
src/exact.py         ground truth: brute force, GenericJoin, Yannakakis counting
src/baselines.py     materialise-then-sample and the naive random-walk sampler

run_tests.py         correctness checks, run this first
run_experiments.py   E1-E6
run_four_cycle.py    E8, the second query shape
run_real_data.py     E7, the two SNAP graphs
run_timing.py        E9 preprocessing and E10 timings, medians of five runs

results/             CSV output and figures, as used in the report
CS580_project report .pdf   the final report
data/                where the SNAP graphs go, see data/README.md
```

## Reproducing

```bash
pip3 install -r requirements.txt

python3 run_tests.py          # correctness, prints ALL CHECKS PASSED
python3 run_experiments.py    # E1 to E6
python3 run_four_cycle.py     # E8
python3 run_timing.py         # E9, E10
python3 run_real_data.py      # E7, needs the SNAP graphs in data/ first
```

Each script writes its numbers to `results/` as CSV and its figures as PNG.

Every experiment seeds its own random number generator, so trial counts,
estimates and error percentages reproduce exactly on any machine. Wall-clock
timings will of course differ from the ones in the report, which were measured
on an Apple silicon MacBook Pro.

`run_experiments.py`, `run_four_cycle.py` and `run_timing.py` take a few
minutes each. `run_real_data.py` takes longer, mostly in `list_triangles` on
soc-Epinions1.

## Scope

We implement the core sampler of Section 5.4 and the estimator built on it. We
do **not** implement the GHD-based extension (GHDCardEst, Algorithm 3 and
Theorem 2), the geometric search over a guess for OUT, or the median trick for
confidence amplification. The setting is static with no updates, and all
relations are binary. Section 9 of the report states the limitations in full.

## Who did what

See [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## References

The full reference list is in Section 11 of the report. The datasets are
[wiki-Vote](https://snap.stanford.edu/data/wiki-Vote.html) and
[soc-Epinions1](https://snap.stanford.edu/data/soc-Epinions1.html) from
J. Leskovec and A. Krevl, *SNAP Datasets*, 2014.
