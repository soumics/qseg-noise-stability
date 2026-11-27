"""Run equi02: exact D4 equivariance of the block-partition operator on square crops (20 BSDS500 test images, 320x320).

For each g in D4 (rot90^k, and the same after a transpose): spectrum of H(gI) vs H(I) (max abs diff of the 10 lowest
eigenvalues) and ground-state mask agreement after mapping regions by g. Controls that are NOT symmetries: a one-pixel
shift (block alignment broken) and SLIC superpixels recomputed on the transformed image.
Usage: python equi02.py <run_dir>
"""
import json
import os
import sys

import numpy as np
from scipy.linalg import eigh
from skimage.segmentation import slic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
D4 = [(k, t) for t in (False, True) for k in range(4)]


def g(a, k, t):
    return np.rot90(a.T if t else a, k)


def solve(P, im, lam=3.0):
    op = q.operator(P, im, lam)
    ev, V = eigh(op["H"], subset_by_index=[0, 9])
    psi = np.abs(V[:, 0])
    return ev, (psi ** 2 > 1 / P.n)[P.lab]


rows = []
for p in q.bsds_list("test")[:20]:
    im = q.load_gray(p)
    y0, x0 = (im.shape[0] - 320) // 2, (im.shape[1] - 320) // 2
    im = im[y0:y0 + 320, x0:x0 + 320]
    for b in (16, 32):
        P = q.Partition(q.grid_labels(im.shape, b))
        ev0, m0 = solve(P, im)
        for k, t in D4:
            ev, m = solve(P, g(im, k, t))
            rows.append(dict(img=os.path.basename(p), part=f"grid{b}", g=f"r{k}{'t' if t else ''}",
                             dev=float(np.abs(ev - ev0).max()), mask_dis=float(np.mean(m != g(m0, k, t)))))
        ev, m = solve(P, np.roll(im, 1, axis=1))
        rows.append(dict(img=os.path.basename(p), part=f"grid{b}", g="shift1", dev=float(np.abs(ev - ev0).max()),
                         mask_dis=float(np.mean(m != np.roll(m0, 1, axis=1)))))
    lab = slic(im, n_segments=150, compactness=0.1, channel_axis=None, start_label=0)
    ev0, m0 = solve(q.Partition(lab), im)
    for k, t in D4[1:]:
        gi = g(im, k, t)
        lab2 = slic(gi, n_segments=150, compactness=0.1, channel_axis=None, start_label=0)
        ev, m = solve(q.Partition(lab2), gi)
        rows.append(dict(img=os.path.basename(p), part="slic150", g=f"r{k}{'t' if t else ''}",
                         dev=float(np.abs(ev - ev0).max()), mask_dis=float(np.mean(m != g(m0, k, t)))))
    print(os.path.basename(p), flush=True)
json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
for part in ("grid16", "grid32", "slic150"):
    for kind in ("D4", "shift1"):
        r = [x for x in rows if x["part"] == part and ((x["g"] == "shift1") == (kind == "shift1"))]
        if r:
            print(part, kind, len(r), "max dev %.2e" % max(x["dev"] for x in r),
                  "max mask dis %.4f mean %.4f" % (max(x["mask_dis"] for x in r), np.mean([x["mask_dis"] for x in r])))
