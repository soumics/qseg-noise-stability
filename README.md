# Noise stability of ground-state segmentation with image-induced Schrödinger operators

This repository contains the code for the paper

> S. Sarkar, *"Noise Stability of Ground-State Segmentation with Image-Induced Schrödinger Operators: First-Order
> Bounds, Computable Certificates, and Exact Lattice Symmetry,"* submitted to IEEE Transactions on Image Processing.

It reproduces every table and figure of the paper on the BSDS500 dataset.

---

## 1. What the code does

A grayscale image is turned into a graph on a partition of the pixels into regions (regular blocks or superpixels).
On that graph the code builds the operator

```
H = L(w) + diag(phi)
```

- `L(w)` is the weighted graph Laplacian. The weight between neighbouring regions `i` and `j` is
  `w_ij = exp(-(m_i - m_j)^2 / (2 sigma_w^2))`, where `m_i` is the mean intensity of region `i`.
- `phi_i = nu * mean over region i of |Sobel gradient|^2` is the potential.

The **ground state** `psi` (eigenvector of the smallest eigenvalue) is thresholded at `psi_i^2 > 1/n` to give a
binary mask. Alternatively, the `K` lowest eigenvectors are clustered with k-means.

Given Gaussian noise of known level `sigma`, the code computes:

| Quantity | Paper | Function in `src/qseg2.py` |
|---|---|---|
| observed angle between the clean and the noisy ground state, energy shift, label changes | Section VI | `observed` |
| a-priori bound on `tan(theta)` (needs the clean image) | Theorem 1 | `prior_bounds2` |
| residual Davis–Kahan bound (for comparison) | Remark 2 | `prior_bounds` |
| bound on the fraction of regions whose label changes | Theorem 2 | `mask_bound` |
| **certificate computed from the noisy image only** | Corollary 2, Algorithm 1 | `post_bounds` |

---

## 2. Repository layout

```
.
├── README.md                this file
├── LICENSE                  MIT licence
├── Dockerfile               pinned environment (Python 3.9)
├── requirements.txt         the same versions for pip
├── reproduce_all.sh         runs every experiment of the paper, in order
├── configs/                 parameter settings used in the paper (JSON)
│   ├── best_superpixels.json     selected settings for the superpixel benchmark (Table II, top)
│   ├── best_blocks16.json        16x16-block benchmark (Table II, bottom)
│   ├── best_blocks16_extra.json  SC and NJW on 16x16 blocks (Table II, bottom)
│   └── best_blocks32.json        32x32-block benchmark with the certificate (Table II, bottom)
└── src/
    ├── qseg2.py             core library: partitions, operator, noise envelopes, all bounds, certificate
    ├── thm02.py             bound study (Section VI-B, Table III, Fig. 3)
    ├── slack.py             where the bounds lose tightness, event-failure rates (Section VI-B, VII)
    ├── gen_table_bounds.py  LaTeX rows of Table III
    ├── seg01.py             segmentation benchmark: parameter selection (tune) and evaluation (test)
    ├── merge_best.py        merges several tune runs into one selection file (best.json)
    ├── gen_table_bench.py   LaTeX rows of Table II
    ├── blocks_summary.py    summary of the fixed-block benchmark and certificate values
    ├── analyze.py           summaries and Figs. 2 and 3 (JPEG and EPS)
    ├── equi02.py            exact D4 symmetry on block partitions (Section VI-C)
    ├── equi03.py            exact D4 symmetry on the pixel graph (Section VI-C)
    ├── margin01.py          margin profile versus label changes (Section VI-B)
    ├── fig_overview.py      Fig. 1
    └── fig_example.py       example masks used in Fig. 1
```

Folders created when you run the code (ignored by git): `data/` (dataset), `runs/` (results), `figures/` (plots).

---

## 3. Installation

You need either Docker (recommended, exact versions) or Python 3.9 with pip.

### Option A: Docker (recommended)

```bash
git clone https://github.com/soumics/qseg-noise-stability.git
cd qseg-noise-stability
docker build -t qseg .
```

Every command below can then be run inside the container like this:

```bash
docker run --rm -w /work -v "$PWD":/work qseg <command>
# example:
docker run --rm -w /work -v "$PWD":/work qseg python src/equi03.py runs/equi03
```

To stop a long run from taking every core, add `--cpus=6` to `docker run`.

### Option B: pip

```bash
git clone https://github.com/soumics/qseg-noise-stability.git
cd qseg-noise-stability
python3.9 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Tested versions: numpy 1.26.4, scipy 1.11.4, scikit-image 0.22.0, scikit-learn 1.3.2. No GPU is needed.

---

## 4. Dataset (BSDS500)

The dataset is not included. Download and extract it into `data/`:

```bash
mkdir -p data
cd data
wget https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz   # 68 MB
mkdir -p BSR_bsds500
tar -xzf BSR_bsds500.tgz -C BSR_bsds500
cd ..
```

The scripts expect this structure:

```
data/BSR_bsds500/BSR/BSDS500/data/images/{train,val,test}/*.jpg
data/BSR_bsds500/BSR/BSDS500/data/groundTruth/{train,val,test}/*.mat
```

If the dataset is somewhere else, point the environment variable `QSEG_DATA` to the folder that contains
`BSR_bsds500`, for example `export QSEG_DATA=/path/to/datasets`.

Check that it is found:

```bash
python -c "import sys; sys.path.insert(0,'src'); import qseg2 as q; print(len(q.bsds_list('test')), 'test images')"
# expected output: 200 test images
```

---

## 5. Quick start: certificate for one image

```python
import sys; sys.path.insert(0, "src")
import numpy as np
import qseg2 as q

img = q.load_gray(q.bsds_list("test")[0])           # grayscale image in [0, 1]
P = q.Partition(q.grid_labels(img.shape, 32))        # 32x32 blocks: a partition independent of the noise
nu, sigma, sigma_w = 1.0, 0.01, 0.3                  # potential weight, noise level, edge-weight scale

# clean operator and ground state
op = q.operator(P, img, nu, sigma_w)
ev, V, psi = q.ground(op["H"])
mask = (psi ** 2 > 1 / P.n)[P.lab]                   # ground-state mask, back on the pixel grid

# noisy image and its operator
noisy = img + np.random.default_rng(0).normal(0, sigma, img.shape)
opn = q.operator(P, noisy, nu, sigma_w)
evn, Vn, _ = q.ground(opn["H"])

obs = q.observed(op, ev, V, opn, evn, Vn)                 # true deviation (needs both images)
thm1 = q.prior_bounds2(P, op, ev, V, nu, sigma, sw=sigma_w)  # Theorem 1 (needs the clean image)
cert = q.post_bounds(P, opn, evn, Vn, nu, sigma, sw=sigma_w) # Corollary 2 (needs the noisy image only)

print("observed tan(theta):", obs["tan_obs"])
print("Theorem 1 bound    :", thm1["tan2"])
print("certificate        :", cert["tan_post"])
```

Example output: observed `2.5e-05`, Theorem 1 `2.8e-04`, certificate `1.4e-02`. Every bound holds with
probability at least 1 − α (default α = 0.1). A value of `inf` means the bound's condition (μ > 0) is not met at this
noise level.

---

## 6. Reproducing the paper

### Everything in one command

```bash
NW=6 ./reproduce_all.sh          # NW = number of worker processes
```

This runs all experiments in the order below and writes logs to `runs/` and figures to `figures/`. On 6 CPU cores
it takes about 4–5 hours, most of it in the bound study. With Docker:

```bash
docker run --rm --cpus=6 -w /work -v "$PWD":/work -e NW=6 qseg ./reproduce_all.sh
```

### Step by step

The steps can also be run separately. Times are for 6 cores.

#### Step 1: bound study (Section VI-B, Table III, Fig. 3), about 2 hours

```bash
python src/thm02.py runs/bounds 6                          # 500 images x 3 partitions x 4 nu x 5 sigma x 2 draws
python src/analyze.py bounds runs/bounds figures > runs/bounds.log
python src/slack.py runs/bounds > runs/bounds_slack.log
python src/gen_table_bounds.py runs/bounds > runs/table3_rows.tex
```

- `runs/bounds/rows.json`: one record per noisy operator (60,000 in total).
- `runs/bounds/summary.json` and `runs/bounds.log`: medians per setting; the first line counts violations (expected 0).
- `figures/fig_bound_ratio.{jpeg,eps}`: Fig. 3.
- `runs/table3_rows.tex`: the rows of Table III.

Two smaller studies on 100 images (about 10 minutes each):

```bash
# accuracy-optimal edge-weight scale sigma_w = 0.05 ("Edge-weight scale" paragraph)
SW=0.05 LAMS=1,3 PARTS=grid32,slic150 NIMG=100 python src/thm02.py runs/bounds_sw005 6
# classical Davis-Kahan bound with the realised noise norm (oracle baseline)
SW=0.3 LAMS=1 PARTS=grid16,grid32,slic150 NIMG=100 python src/thm02.py runs/bounds_dk 6
python src/slack.py runs/bounds_dk > runs/bounds_dk.log
```

Options of `thm02.py`, set as environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `SW` | edge-weight scale sigma_w | `0.3` |
| `LAMS` | potential weights nu (comma separated) | `0.3,1,3,10` |
| `PARTS` | partitions: `grid16`, `grid32` (blocks), `slic150` (SLIC on the clean image) | all three |
| `NIMG` | number of images (evenly spaced over train, val and test) | `500` |

#### Step 2: parameter selection on train + val (Section VI-A), about 45 minutes

All spectral methods share the same superpixels and the same grid. The grid is split into three runs:

```bash
NW=6 python src/seg01.py tune runs/tune_a
NW=6 SWS=0.01,0.015,0.02,0.03 KS=2,6,8,10,12,16 python src/seg01.py tune runs/tune_b
NW=6 SWS=0.005,0.0075 KS=2,8,12,16 python src/seg01.py tune runs/tune_c
python src/merge_best.py runs/best runs/tune_a runs/tune_b runs/tune_c
```

`runs/best/best.json` should be identical to `configs/best_superpixels.json`, the selection used in the paper. To
skip this step, copy that file: `mkdir -p runs/best && cp configs/best_superpixels.json runs/best/best.json`.

Options of `seg01.py`, set as environment variables:

| Variable | Meaning | Default |
|---|---|---|
| `NW` | worker processes | `6` |
| `SWS` | sigma_w grid | `0.05,0.1,0.2` |
| `KS` | number of segments K | `2,3,4,6,8` |
| `LAMS` | nu grid | `1,3,10,30,100,300` |
| `PART` | `slic` (superpixels from the observed image) or `gridB` (B x B blocks, e.g. `grid16`) | `slic` |
| `CERT` | `1` = also compute the certificate of Corollary 2 for the ground-state mask | off |

Method names in the files: `QSGS` = ground-state mask, `QS` = k-means on the K lowest states of H, `SCU` =
unnormalised spectral clustering, `NCUT` = normalised cuts, `NJW` = Ng–Jordan–Weiss, `FH` = Felzenszwalb–Huttenlocher.
The suffix `-K2` marks the K = 2 selection.

#### Step 3: benchmark on the 200 test images (Section VI-D, Table II top, Fig. 2), about 10 minutes

```bash
NW=6 python src/seg01.py test runs/test runs/best
python src/analyze.py bench runs/test figures > runs/test.log
```

- `runs/test.log`: PRI, VI, covering and VI to the noise-free output, each with a 95% bootstrap interval, at
  sigma = 0, 0.02, 0.05 and 0.1. It ends with the paired differences between methods.
- `figures/fig_benchmark.{jpeg,eps}`: Fig. 2.

#### Step 4: fixed blocks with the certificate (Table II bottom), about 15 minutes

```bash
for c in blocks16 blocks16_extra blocks32; do mkdir -p runs/sel_$c; cp configs/best_$c.json runs/sel_$c/best.json; done
NW=6 PART=grid16 CERT=1 python src/seg01.py test runs/blk16  runs/sel_blocks16
NW=6 PART=grid16 CERT=1 python src/seg01.py test runs/blk16b runs/sel_blocks16_extra
NW=6 PART=grid32 CERT=1 python src/seg01.py test runs/blk32  runs/sel_blocks32
python src/blocks_summary.py runs/blk16 runs/blk16b runs/blk32 > runs/blocks.log
python src/gen_table_bench.py > runs/table2_rows.tex
```

For the ground-state mask, `runs/blocks.log` reports the fraction of images whose certificate is finite and at
most 0.1, and the median certificate value. The parameter selection on blocks itself is
`NW=6 PART=grid16 SWS=0.05,0.1,0.3 KS=2,4,8,12 python src/seg01.py tune runs/blocktune`.

#### Step 5: symmetry, margins and Fig. 1, about 15 minutes

```bash
python src/equi02.py runs/equi02 > runs/equi02.log      # D4 on 16x16 and 32x32 blocks, plus non-symmetric controls
python src/equi03.py runs/equi03 > runs/equi03.log      # D4 on the pixel graph (64x64 crops)
python src/margin01.py runs/margin01 > runs/margin01.log
python src/fig_overview.py figures                     # Fig. 1
```

Expected results: D4 eigenvalue deviations below 1e-14 and no mask disagreement. The one-pixel shift and the SLIC
controls do change the mask.

---

## 7. Where each result of the paper comes from

| Paper item | Command (step) | Output |
|---|---|---|
| Table III, Fig. 3, Validity and Tightness paragraphs | Step 1 | `runs/bounds.log`, `runs/table3_rows.tex`, `figures/fig_bound_ratio.*` |
| Slack sources (Section VII), event-failure rate | Step 1 | `runs/bounds_slack.log` |
| Edge-weight scale paragraph | Step 1, `bounds_sw005` | `runs/bounds_sw005/rows.json` |
| Classical Davis–Kahan oracle | Step 1, `bounds_dk` | `runs/bounds_dk.log` |
| Selected parameters (Section VI-A) | Step 2 | `runs/best/best.json` |
| Table II (top), Fig. 2, paired differences | Step 3 | `runs/test.log`, `runs/table2_rows.tex` |
| Table II (bottom), certified pipeline | Step 4 | `runs/blocks.log`, `runs/table2_rows.tex` |
| Section VI-C (identities and symmetry) | Steps 1 and 5 | `runs/bounds.log` (identity errors), `runs/equi02.log`, `runs/equi03.log` |
| Margin band (95% of flips within 0.05) | Step 5 | `runs/margin01.log` |
| Fig. 1 | Step 5 | `figures/fig_overview.*` |

Random numbers come from fixed integer seeds, so repeated runs give the same numbers. Timings and the last digits
of eigen-solver round-off may differ slightly between machines.

---

## 8. Troubleshooting

- **`0 test images` or `FileNotFoundError`**: the dataset is not where the scripts look. See Section 4 or set
  `QSEG_DATA`.
- **The computer becomes slow**: lower `NW`, keep `OMP_NUM_THREADS=1`, or limit Docker with `--cpus`.
- **Out of memory**: the bound study keeps sparse stencil matrices for every partition. About 1 GB per worker is
  enough; use fewer workers on small machines.
- **`inf` in a bound**: not an error. The bound's spectral condition (μ > 0) fails at that noise level, so the bound
  says nothing there. The paper reports how often this happens.

---

## 9. Citation

```bibtex
@article{sarkar_qseg_noise,
  author  = {Soumic Sarkar},
  title   = {Noise Stability of Ground-State Segmentation with Image-Induced {Schr\"odinger} Operators:
             First-Order Bounds, Computable Certificates, and Exact Lattice Symmetry},
  journal = {IEEE Transactions on Image Processing},
  note    = {submitted},
  year    = {2026}
}
```

## 10. Licence

MIT, see `LICENSE`. BSDS500 is not redistributed here and keeps its own terms of use.
