"""Fig. 1: example of the operator on one BSDS500 test image (benchmark settings: SLIC 400, sw .05, lam 3).
Panels: image; ground-state occupation n psi_i^2 on regions; mask; mask at sigma = 0.05 (SLIC recomputed);
and the same on 32x32 blocks with the a-priori bound value. Usage: python fig_example.py <fig_dir>"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa: E402
import seg01  # noqa: E402

out = sys.argv[1]
p = [x for x in q.bsds_list("test") if os.path.basename(x).startswith("3096")]
p = p[0] if p else q.bsds_list("test")[0]
im = q.load_gray(p)
rng = np.random.default_rng(20261127)
imn = im + rng.normal(0, 0.05, im.shape)


def occ(imx, sw=0.05, lam=3.0):
    lab = seg01.superpixels(imx)
    P, m, g2m = seg01.features(imx, lab)
    r, _ = seg01.segment("QSGS", P, m, lam * g2m, sw, 2, 0)
    from scipy.linalg import eigh
    i, j = P.edges[:, 0], P.edges[:, 1]
    H = q.laplacian(P.n, P.edges, np.exp(-(m[i] - m[j]) ** 2 / (2 * sw ** 2))) + np.diag(lam * g2m)
    psi = eigh(H, subset_by_index=[0, 0])[1][:, 0]
    return (P.n * psi ** 2)[lab], r[lab]


o0, m0 = occ(im)
o1, m1 = occ(imn)
fig, axs = plt.subplots(1, 4, figsize=(7.0, 1.45))
for ax, (a, t) in zip(axs, ((im, "(a) image"), (np.log10(np.maximum(o0, 1e-3)), "(b) $\\log_{10} n\\psi_i^2$"),
                            (m0, "(c) mask, $\\sigma=0$"), (m1, "(d) mask, $\\sigma=0.05$"))):
    ax.imshow(a, cmap="gray" if t.startswith("(a)") or "mask" in t else "viridis", interpolation="nearest")
    ax.set_title(t, fontsize=7)
    ax.axis("off")
os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_example.jpeg"), dpi=300, bbox_inches="tight", pil_kwargs={"quality": 95})
fig.savefig(os.path.join(out, "fig_example.eps"), bbox_inches="tight")
print(os.path.basename(p), "mask frac", m0.mean(), m1.mean(), "disagree", np.mean(m0 != m1))
