# Datasets

The two SNAP graphs are not committed here: they are public, and together they
are larger than belongs in a git repository. `run_real_data.py` reads every
`.txt` file in this folder, so download them before running E7:

```bash
cd data
curl -O https://snap.stanford.edu/data/wiki-Vote.txt.gz
curl -O https://snap.stanford.edu/data/soc-Epinions1.txt.gz
gunzip *.gz
cd ..
```

| file              | edges   | vertices | source |
|-------------------|---------|----------|--------|
| wiki-Vote.txt     | 103,689 | 7,115    | https://snap.stanford.edu/data/wiki-Vote.html |
| soc-Epinions1.txt | 508,837 | 75,879   | https://snap.stanford.edu/data/soc-Epinions1.html |

Both are directed graphs, loaded as a single binary edge relation with
duplicate edges and self-loops discarded. The SNAP pages quote undirected
triangle counts; the numbers in our report are triangle-join answers under the
query `q(x,y,z) :- R(x,y), R(y,z), R(x,z)`, which are ordered triples and are
not directly comparable.

web-Google was named in our proposal but excluded from the evaluation. At 5.1M
edges the self-join would build three indexes over the same relation, which we
measured at 137.7 MB for 508,837 edges and projects to roughly 1.4 GB, and the
materialisation baseline would additionally hold around 13.4M answers in
memory. Section 9 of the report records this.
