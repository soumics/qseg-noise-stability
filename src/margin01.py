"""Run margin01: margin profile of the ground-state mask in the benchmark setting and its link to label changes.
50 BSDS500 test images, SLIC (400) on the CLEAN image kept fixed, sw .05, lam 3, sigma .02, 3 draws.
Reports: fraction of regions with |n psi_i^2 - 1| < tau, and among flipped regions the fraction below tau."""
import json, os, sys
import numpy as np
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q, seg01  # noqa
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
taus = (0.05, 0.1, 0.25, 0.5)
res = []
for k, p in enumerate(q.bsds_list("test")[:50]):
    im = q.load_gray(p)
    lab = seg01.superpixels(im)
    def gs(imx):
        P, m, g2m = seg01.features(imx, lab)
        i, j = P.edges[:, 0], P.edges[:, 1]
        H = q.laplacian(P.n, P.edges, np.exp(-(m[i] - m[j]) ** 2 / (2 * .05 ** 2))) + np.diag(3.0 * g2m)
        return P.n * eigh(H, subset_by_index=[0, 0])[1][:, 0] ** 2
    y0 = gs(im)
    marg = np.abs(y0 - 1)
    for rep in range(3):
        y1 = gs(im + np.random.default_rng([20261127, k, rep]).normal(0, .02, im.shape))
        fl = (y0 > 1) != (y1 > 1)
        res.append(dict(prof=[float(np.mean(marg < t)) for t in taus], flip=float(fl.mean()),
                        flip_small=[float(np.mean(marg[fl] < t)) if fl.any() else np.nan for t in taus]))
json.dump(res, open(os.path.join(out, "rows.json"), "w"))
print("tau", taus)
print("frac regions with margin<tau", np.round(np.mean([r["prof"] for r in res], 0), 3))
print("mean flipped region frac", round(np.mean([r["flip"] for r in res]), 4))
print("among flipped, frac margin<tau", np.round(np.nanmean([r["flip_small"] for r in res], 0), 3))
