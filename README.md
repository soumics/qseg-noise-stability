# Noise stability of ground-state segmentation with image-induced Schrödinger operators

Code for the paper *"Noise Stability of Ground-State Segmentation with Image-Induced Schrödinger Operators:
First-Order Bounds, Computable Certificates, and Exact Lattice Symmetry"* (S. Sarkar, submitted to IEEE Transactions
on Image Processing).

The code builds the region-graph operator H = L(w) + diag(φ) from a grayscale image, computes its ground state and
mask, evaluates the a-priori bound (Theorem 1), the fractional mask bound (Theorem 2), the energy bound (Corollary 1)
and the a-posteriori certificate (Corollary 2, Algorithm 1), and reproduces every table and figure of the paper.

## Layout

| File | Purpose |
|---|---|
| `src/qseg2.py` | operator, partitions, noise envelopes, all bounds, the certificate, observed deviations |
| `src/thm02.py` | bound study (Section VI-B, Table III, Fig. 3) |
| `src/slack.py`, `src/gen_table_bounds.py` | slack decomposition and Table III rows |
| `src/seg01.py` | segmentation benchmark: parameter selection (`tune`) and test (`test`) |
| `src/gen_table_bench.py`, `src/blocks_summary.py` | Table II rows and the fixed-block summary |
| `src/analyze.py` | summaries and Figs. 2-3 (JPEG and EPS) |
| `src/equi02.py`, `src/equi03.py` | exact D4 symmetry checks (Section VI-C) |
| `src/margin01.py` | margin profile versus label changes |
| `src/fig_overview.py`, `src/fig_example.py` | Fig. 1 |

## Setup

1. Download BSDS500 (`BSR_bsds500.tgz`, Arbeláez et al., TPAMI 2011) and extract it so that
   `data/BSR_bsds500/BSR/BSDS500/data/{images,groundTruth}` exists, or set `QSEG_DATA` to the folder that contains
   `BSR_bsds500`.
2. Build the environment (pinned versions):
   ```
   docker build -t qseg .
   ```
   or `pip install -r requirements.txt` with Python 3.9.

All random numbers come from fixed integer seeds, so the runs are reproducible.

## Reproducing the paper

Run from the repository root (inside the container: `docker run --rm -v $PWD:/work qseg ...`).
The thread count can be limited with `OMP_NUM_THREADS=1`; the scripts parallelise over images.

```
# Section VI-B: bound study on all 500 images (about 2 h on 6 cores)
python src/thm02.py runs/thm03 6
python src/analyze.py bounds runs/thm03 figures
python src/slack.py runs/thm03
python src/gen_table_bounds.py runs/thm03

# sigma_w = 0.05 study and classical Davis-Kahan oracle (100 images)
SW=0.05 LAMS=1,3 PARTS=grid32,slic150 NIMG=100 python src/thm02.py runs/thm04sw05 6
SW=0.3 LAMS=1 PARTS=grid16,grid32,slic150 NIMG=100 python src/thm02.py runs/thm05dk 3

# Section VI-D: parameter selection on train+val (each grid in its own run; selection = best covering over all)
python src/seg01.py tune runs/tune_a
SWS=0.01,0.015,0.02,0.03 KS=2,6,8,10,12,16 python src/seg01.py tune runs/tune_b
SWS=0.005,0.0075 KS=2,8,12,16 python src/seg01.py tune runs/tune_c
# write the merged selection to runs/best/best.json, then test on the 200 test images
python src/seg01.py test runs/test runs/best
python src/analyze.py bench runs/test figures

# fixed 16x16 / 32x32 blocks with the certificate
PART=grid16 SWS=0.05,0.1,0.3 KS=2,4,8,12 python src/seg01.py tune runs/blocktune
PART=grid32 CERT=1 python src/seg01.py test runs/blk32 <dir with best.json>

# Section VI-C and Fig. 1
python src/equi02.py runs/equi02
python src/equi03.py runs/equi03
python src/margin01.py runs/margin01
python src/fig_overview.py figures
```

The selected settings used in the paper are listed in Section VI-A.

## Licence

MIT (see `LICENSE`). BSDS500 is not redistributed here; see its own terms.
