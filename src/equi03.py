"""Run equi03: exact D4 equivariance of the PIXEL-graph operator (block size 1), 10 BSDS500 test crops 64x64, nu = 3,
sw = 0.3; 10 lowest eigenvalues and ground-state mask for the 7 non-identity elements of D4. Usage: python equi03.py <dir>"""
import json, os, sys
import numpy as np
from scipy.linalg import eigh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
P = q.Partition(q.grid_labels((64, 64), 1))
def solve(im):
    op = q.operator(P, im, 3.0)
    ev, V = eigh(op["H"], subset_by_index=[0, 9])
    return ev, (np.abs(V[:, 0]) ** 2 > 1 / P.n).reshape(64, 64)
rows = []
for p in q.bsds_list("test")[:10]:
    im = q.load_gray(p); y0, x0 = (im.shape[0] - 64) // 2, (im.shape[1] - 64) // 2
    im = im[y0:y0 + 64, x0:x0 + 64]
    ev0, m0 = solve(im)
    for t in (False, True):
        for k in range(4):
            if k == 0 and not t: continue
            g = lambda a: np.rot90(a.T if t else a, k)
            ev, m = solve(g(im))
            rows.append(dict(dev=float(np.abs(ev - ev0).max()), dis=float(np.mean(m != g(m0)))))
json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
print("pixel graph 64x64: cases", len(rows), "max eig dev %.2e" % max(r["dev"] for r in rows), "max mask disagreement %.4f" % max(r["dis"] for r in rows))
