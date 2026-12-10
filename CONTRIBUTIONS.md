# Contributions

CS580 final project, Option (iii) — *Uniform Sampling over Joins: An Empirical
Study of Degree-Based Rejection Sampling*.

**Maliha Syeda** ([@syedamalihafatima](https://github.com/syedamalihafatima))
**Swathi Mohan Kumar** ([@Swathi245786](https://github.com/Swathi245786))

The work was divided evenly across all four phases of the project — reading the
paper, building the implementation, running the experiments and writing the
report. Neither of us owned a whole layer alone: each of us implemented part of
the algorithm, ran half of the experiments, and wrote roughly half of the
report. Every component was reviewed by the other author before it was used.

## Maliha Syeda

**Paper study.** Sections 3 and 5.4 of Kim et al.: the sampling procedure, the
uniformity argument, and Lemma 2 establishing that the retention probability is
at most one. Established why dividing by the number of tied maximising atoms is
required for correctness rather than merely conservative.

**Implementation.** The fractional edge cover LP and the AGM machinery
(`src/cover.py`). The DRS sampler and the output-size estimator (`src/drs.py`).

**Experiments.** E1, uniformity, including the chi-square methodology and the
naive random-walk comparison. E4, estimation accuracy against sample budget.
E6, skew and selectivity.

**Report.** Sections 1–3 — introduction and contributions, background and
notation, and the algorithm with its uniformity and runtime analysis — and
Section 9, limitations.

## Swathi Mohan Kumar

**Paper study.** Theorem 1 and the Õ(AGM/OUT) guarantee. The size estimator and
its success-count stopping rule, including the finite-sample bias. The scope of
the GHD-based extension that we excluded.

**Implementation.** Graph loading and the three generators, including the
core+padding construction that holds IN fixed while varying OUT
(`src/graphs.py`). The indexed access layer giving Degree, Access, Exist and
Sample in constant time (`src/index.py`). Exact evaluation and the baselines
(`src/exact.py`, `src/baselines.py`).

**Experiments.** E2, cost against AGM/OUT, the central experiment. E3, scaling
with input size. E5a and E5b against exact counting and materialisation. E7 on
the two SNAP graphs. E8, the 4-cycle. E9 and E10, preprocessing and the
median-of-five timings.

**Report.** Sections 4–8 — implementation, experimental setup, datasets,
experimental results and discussion — and Section 10, code and reproducibility.

## Joint work

Selecting the paper and writing the project proposal. The correctness strategy:
validating every component against a slower but obviously correct reference
before taking any performance measurement. Deciding to separate the timing and
memory passes once we found that `tracemalloc` distorted the comparison. Review
of each other's code and sections, and the final pass over the report.
