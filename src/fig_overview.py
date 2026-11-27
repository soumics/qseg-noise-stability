"""Overview figure: problem statement (top) and the chain of results (bottom). JPEG + EPS.
Image thumbnails from BSDS500 test image 100007 (same settings as fig_example.py). Usage: python fig_overview.py <fig_dir>"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa: E402
import seg01  # noqa: E402

out = sys.argv[1]
p = [x for x in q.bsds_list("test") if os.path.basename(x).startswith("100007")][0]
im = q.load_gray(p)
imn = im + np.random.default_rng(20261127).normal(0, 0.05, im.shape)


def ground(imx, sw=0.05, lam=3.0):
    from scipy.linalg import eigh
    lab = seg01.superpixels(imx)
    P, m, g2m = seg01.features(imx, lab)
    i, j = P.edges[:, 0], P.edges[:, 1]
    H = q.laplacian(P.n, P.edges, np.exp(-(m[i] - m[j]) ** 2 / (2 * sw ** 2))) + np.diag(lam * g2m)
    psi = eigh(H, subset_by_index=[0, 0])[1][:, 0]
    return np.log10(np.maximum(P.n * psi ** 2, 1e-3))[lab], (P.n * psi ** 2 > 1)[lab]


o0, m0 = ground(im)
o1, m1 = ground(imn)

BLUE, ORANGE, AQUA, YELLOW, MAG = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "mathtext.fontset": "cm"})
fig = plt.figure(figsize=(7.0, 3.55))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 51)
ax.axis("off")


def box(x, y, w, h, text, color, fs=6.6, bold=False):
    rgb = np.array([int(color[k:k + 2], 16) for k in (1, 3, 5)]) / 255.0
    light = 0.87 + 0.13 * rgb  # opaque tint (EPS has no transparency)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=light,
                                ec=color, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.25,
            weight="bold" if bold else "normal")


def arrow(x0, y0, x1, y1, color="#444444", style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=7, color=color, lw=0.8,
                                 linestyle=ls, shrinkA=1, shrinkB=1))


def thumb(x, y, w, a, cmap="gray"):
    h = w * a.shape[0] / a.shape[1] * (100 / 51) * (3.55 / 7.0)
    axi = fig.add_axes([x / 100, y / 51, w / 100, h / 51])
    axi.imshow(a, cmap=cmap, interpolation="nearest")
    axi.set_xticks([])
    axi.set_yticks([])
    for s in axi.spines.values():
        s.set_linewidth(0.4)
    return h


# ---------------- problem statement (top) ----------------
ax.text(1, 49.3, "Problem", fontsize=8, weight="bold")
tw = 10.5
for (yy, img, occ, msk, lab) in ((37.0, im, o0, m0, "clean $I$"), (25.5, imn, o1, m1, "observed $\\widetilde I=I+\\xi$")):
    thumb(2, yy, tw, img)
    ax.text(2 + tw / 2, yy - 1.6, lab, ha="center", fontsize=6.6)
    box(16, yy + 1.2, 19, 5.0, "$H=L(w)+\\mathrm{diag}(\\varphi)$\non a region graph" if yy > 30 else
        "$\\widetilde H$: weights $\\widetilde w$ AND\npotential $\\widetilde\\varphi$ perturbed", BLUE)
    arrow(2 + tw + 0.3, yy + 3.7, 16, yy + 3.7)
    thumb(38, yy, tw, occ, cmap="viridis")
    ax.text(38 + tw / 2, yy - 1.6, "ground state $\\psi$" if yy > 30 else "$\\widetilde\\psi$", ha="center", fontsize=6.6)
    arrow(35.3, yy + 3.7, 38, yy + 3.7)
    thumb(52, yy, tw, msk)
    ax.text(52 + tw / 2, yy - 1.6, "mask $n\\psi_i^2>1$" if yy > 30 else "mask $\\widetilde{\\mathcal{M}}$", ha="center",
            fontsize=6.6)
    arrow(48.7, yy + 3.7, 52, yy + 3.7)
box(67, 26.0, 31.5, 21.0, "", ORANGE)
ax.text(82.75, 43.6, "Questions", ha="center", fontsize=7, weight="bold")
ax.text(68.3, 35.0,
        "1. Angle $\\theta=\\angle(\\psi,\\widetilde\\psi)$ with prob. $\\geq 1-\\delta$?\n"
        "2. Fraction of regions whose label flips,\n    $|\\mathcal{M}\\triangle\\widetilde{\\mathcal{M}}|/n$?\n"
        "3. Both computable from $\\widetilde I$ and $\\sigma$ only?\n"
        "4. Which motions are exact symmetries?",
        fontsize=6.6, va="center", linespacing=1.45)
arrow(63.0, 40.7, 67, 38.5)
arrow(63.0, 29.2, 67, 31.5)
ax.plot([0.8, 99.2], [22.4, 22.4], color="#bbbbbb", lw=0.6)

# ---------------- solution process (bottom) ----------------
ax.text(1, 20.4, "Solution process", fontsize=8, weight="bold")
y, h = 9.5, 8.6
box(1.5, y, 17.0, h, "Lemma 1\nexact noise\ndecomposition\n$\\eta_e,\\ \\ell=G\\xi,\\ q_i\\geq0$", BLUE, fs=6.2)
box(21.5, y, 17.0, h, "Lemma 2\nexact Schur identities\n$\\tan\\theta=\\|M^{-1}x\\|$\n$\\widetilde\\lambda_0=\\lambda_0+\\psi^\\top E\\psi-x^\\top M^{-1}x$",
    BLUE, fs=6.2)
box(41.5, y, 19.0, h, "Theorem 1 (a priori)\nfirst-order term $\\Lambda^{-1}Q^\\top F\\xi$:\nGaussian quadratic-form tail\n+ explicit remainders, $1+\\rho/\\mu$",
    AQUA, fs=6.2)
box(63.5, y, 16.5, h, "Theorem 2\nfractional mask bound\nmargin profile\n$+\\,2\\sin\\theta/\\tau$", AQUA)
box(83.0, y, 15.5, h, "Corollary 1\nenergy shift:\nfirst order $+$\nnon-positive term", AQUA)
for x0, x1 in ((18.5, 21.5), (38.5, 41.5), (60.5, 63.5)):
    arrow(x0 + 0.3, y + h / 2, x1 - 0.3, y + h / 2)
ax.add_patch(FancyArrowPatch((51, y + h + 0.3), (90.75, y + h + 0.3), connectionstyle="arc3,rad=-0.12",
                             arrowstyle="-|>", mutation_scale=7, color="#444444", lw=0.8))
box(21.5, 0.8, 39.0, 5.6, "Corollary 2 + Algorithm 1: same chain with $\\widetilde H$ as reference\n"
    "$\\Rightarrow$ certificate on $\\theta$ and on label flips from $\\widetilde I$, $\\sigma$ only", YELLOW, fs=6.4)
arrow(30, y - 0.3, 33, 6.7)
box(63.5, 0.8, 35.0, 5.6, "Proposition 1: exact symmetry group $D_4$\n"
    "(90$^\\circ$ rotations, reflections) of block/pixel graphs", MAG, fs=6.4)

os.makedirs(out, exist_ok=True)
fig.savefig(os.path.join(out, "fig_overview.jpeg"), dpi=300, pil_kwargs={"quality": 95})
fig.savefig(os.path.join(out, "fig_overview.eps"))
print("ok")
