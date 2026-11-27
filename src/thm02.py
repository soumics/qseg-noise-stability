"""Run thm02: numerical test of the v2.1 theorems on all 500 BSDS500 images (train/val/test), grayscale, full size.

Partitions fixed independently of the noise: 16x16 and 32x32 blocks, and SLIC (150 segments) on the clean image.
lam in {0.3, 1, 3, 10}, sigma in {0.005, 0.01, 0.02, 0.03, 0.05}, 2 noise draws each, delta = 0.1.
Per row: observed angle / energy shift / region Hamming distance, the exact-identity residuals (Lemma 2),
event indicators (E1-E3 checked directly), and the bounds: Thm 2 (tan2), the earlier residual-DK form (tan_old),
the a-posteriori certificate (post), the fractional mask bounds (Thm 3). Usage: python thm02.py <run_dir> [workers]
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa: E402

LAMS = tuple(float(v) for v in os.environ.get("LAMS", "0.3,1,3,10").split(","))
SW = float(os.environ.get("SW", "0.3"))
PARTS = tuple(os.environ.get("PARTS", "grid16,grid32,slic150").split(","))
NIMG = int(os.environ.get("NIMG", "500"))
SIGMAS = (0.005, 0.01, 0.02, 0.03, 0.05)
SEED = 20261127
_cache = {}


def partition(kind, im):
    if kind.startswith("grid"):
        key = (kind, im.shape)
        if key not in _cache:
            _cache[key] = q.Partition(q.grid_labels(im.shape, int(kind[4:])))
        return _cache[key]
    from skimage.segmentation import slic
    lab = slic(im, n_segments=150, compactness=0.1, channel_axis=None, start_label=0)
    from skimage.measure import label as cc
    lab = cc(lab + 1, connectivity=1, background=0)  # split disconnected SLIC pieces -> connected regions
    _, lab = np.unique(lab, return_inverse=True)
    return q.Partition(lab.reshape(im.shape))


def job(args):
    idx, path = args
    im = q.load_gray(path)
    rows = []
    for kind in PARTS:
        P = partition(kind, im)
        for lam in LAMS:
            op = q.operator(P, im, lam, SW)
            ev, V, psi = q.ground(op["H"])
            for si, s in enumerate(SIGMAS):
                for rep in range(2):
                    rng = np.random.default_rng([SEED, idx, si, rep, int(kind[-2:]), int(lam * 10)])  # reproducible seeds
                    w = rng.normal(0, s, im.shape)
                    opn = q.operator(P, im + w, lam, SW)
                    evn, Vn, _ = q.ground(opn["H"])
                    o = q.observed(op, ev, V, opn, evn, Vn)
                    t_ = time.perf_counter()
                    b = q.prior_bounds2(P, op, ev, V, lam, s, sw=SW)
                    t_prior = time.perf_counter() - t_
                    # direct event checks
                    eta = b.pop("_K") @ w.ravel()
                    lin = b.pop("_G") @ w.ravel()
                    gxw, gyw = P.Sx @ w.ravel(), P.Sy @ w.ravel()
                    qq = lam * P.means(gxw ** 2 + gyw ** 2)
                    eh, ell, qh, ql = (b.pop(k) for k in ("_eh", "_ell", "_qh", "_ql"))
                    ev_ok = dict(E1=bool(np.all(np.abs(eta) <= eh)), E2=bool(np.all(np.abs(lin) <= ell)),
                                 E3=bool(np.all(qq <= qh)),
                                 Ebar=bool(evn[0] <= b["lam_bar"]), Elow=bool(evn[0] >= b["lam_low"]))
                    old = q.prior_bounds(P, op, ev, V, lam, s, sw=SW)
                    t_ = time.perf_counter()
                    c = q.post_bounds(P, opn, evn, Vn, lam, s, sw=SW)
                    t_post = time.perf_counter() - t_
                    rows.append(dict(img=os.path.basename(path)[:-4], split=path.split(os.sep)[-2], part=kind, n=P.n,
                                     lam=lam, sigma=s, rep=rep, sw=SW, t_prior=t_prior, t_post=t_post, **o, **ev_ok,
                                     **{k: v for k, v in b.items()}, tan_old=old["tan_old"], hd_old=old["hd_old"],
                                     **c))
    return rows


if __name__ == "__main__":
    out = sys.argv[1]
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    os.makedirs(out, exist_ok=True)
    paths = [p for s in ("train", "val", "test") for p in q.bsds_list(s)]
    paths = paths[::max(1, len(paths) // NIMG)][:NIMG]
    t0 = time.time()
    allrows = []
    with Pool(nw) as pool:
        for k, r in enumerate(pool.imap_unordered(job, list(enumerate(paths)), chunksize=1)):
            allrows += r
            if k % 25 == 0:
                print(k, len(paths), round(time.time() - t0), flush=True)
                json.dump(allrows, open(os.path.join(out, "rows.json"), "w"))
    json.dump(allrows, open(os.path.join(out, "rows.json"), "w"))
    print("done", len(allrows), "rows", round(time.time() - t0), "s", flush=True)
