"""Run seg01: BSDS500 segmentation benchmark (grayscale) for the Schrodinger-operator method and spectral baselines.

All methods share the same SLIC superpixels (computed on the OBSERVED image) and the same region graph
(w_ij = exp(-(m_i - m_j)^2 / 2 sw^2) between adjacent superpixels):
  QS-GS   ground-state mask psi0^2 > 1/n of H = L + diag(lam mean|S I|^2)   (K = 2, the readout analysed in the paper)
  QS-K    k-means on the K lowest eigenvectors of H
  SC-U    k-means on the K lowest eigenvectors of L (unnormalised spectral clustering; = QS-K with lam = 0)
  NCUT    k-means on the K lowest generalised eigenvectors L v = mu D v (Shi-Malik relaxation, multiway by k-means)
  NJW     k-means on row-normalised K lowest eigenvectors of D^-1/2 L D^-1/2 (Ng-Jordan-Weiss)
  FH      Felzenszwalb-Huttenlocher graph segmentation on pixels (non-spectral reference; scale tuned)
Metrics against every human segmentation, averaged over annotators: PRI, VI, segmentation covering (covering of
the human segmentation by the machine segmentation).
Modes:  tune <run_dir>  (train+val, sigma = 0: grid over lam, sw, K per method; selects the best fixed setting by mean
        covering)   |   test <run_dir> <tune_dir>  (test split, sigma in {0, .02, .05, .1}, 3 noise seeds)
"""
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh
from sklearn.cluster import KMeans
from skimage.segmentation import felzenszwalb, slic

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qseg2 as q  # noqa: E402

SEED = 20261127
NSP = 400
LAMS = tuple(float(v) for v in os.environ.get("LAMS", "1,3,10,30,100,300").split(","))
SWS = tuple(float(v) for v in os.environ.get("SWS", "0.05,0.1,0.2").split(","))
KS = tuple(int(v) for v in os.environ.get("KS", "2,3,4,6,8").split(","))
FH_SCALES = (100, 300, 1000, 3000)


def gt_list(path):
    m = loadmat(path.replace("images", "groundTruth").replace(".jpg", ".mat"))["groundTruth"][0]
    return [g["Segmentation"][0, 0].astype(np.int64) for g in m]


def contingency(a, b):
    _, a = np.unique(a.ravel(), return_inverse=True)
    _, b = np.unique(b.ravel(), return_inverse=True)
    nb = b.max() + 1
    c = np.bincount(a * nb + b, minlength=(a.max() + 1) * nb).reshape(-1, nb).astype(float)
    return c


def metrics(seg, gts):
    pri = vi = cov = 0.0
    for g in gts:
        c = contingency(seg, g)
        N = c.sum()
        sa, sb = c.sum(1), c.sum(0)
        pairs = N * (N - 1) / 2
        ri = 1 - (0.5 * (np.sum(sa ** 2) + np.sum(sb ** 2)) - np.sum(c ** 2)) / pairs
        p = c / N
        pa, pb = sa / N, sb / N
        nz = p > 0
        ha = -np.sum(pa[pa > 0] * np.log(pa[pa > 0]))
        hb = -np.sum(pb[pb > 0] * np.log(pb[pb > 0]))
        mi = np.sum(p[nz] * np.log(p[nz] / (pa[:, None] * pb[None, :])[nz]))
        # covering of g by seg: sum over regions R of g of |R| max_{R'} IoU(R, R')
        iou = c / (sa[:, None] + sb[None, :] - c)
        cv = np.sum(sb * iou.max(0)) / N
        pri += ri
        vi += ha + hb - 2 * mi
        cov += cv
    k = len(gts)
    return pri / k, vi / k, cov / k


def region_graph(im, lab):
    P = q.Partition.__new__(q.Partition)  # light version: no stencil Gram (not needed here)
    P.lab, P.shape, P.n = lab, lab.shape, int(lab.max()) + 1
    l = lab.ravel()
    P.cnt = np.bincount(l, minlength=P.n).astype(float)
    a = np.r_[lab[:, :-1].ravel(), lab[:-1, :].ravel()]
    b = np.r_[lab[:, 1:].ravel(), lab[1:, :].ravel()]
    k = a != b
    P.edges = np.unique(np.sort(np.c_[a[k], b[k]], 1), axis=0)
    import scipy.sparse as sp
    P.Ind = sp.csr_matrix((np.ones(l.size), (l, np.arange(l.size))), shape=(P.n, l.size))
    P.Sx, P.Sy = q.stencil(lab.shape, q.SX), q.stencil(lab.shape, q.SY)
    return P


def superpixels(im):
    if os.environ.get("PART", "slic").startswith("grid"):
        return q.grid_labels(im.shape, int(os.environ["PART"][4:]))
    lab = slic(im, n_segments=NSP, compactness=0.1, channel_axis=None, start_label=0)
    from skimage.measure import label as cc
    lab = cc(lab + 1, connectivity=1, background=0)
    _, lab = np.unique(lab, return_inverse=True)
    return lab.reshape(im.shape)


_PF = {}


def _full_partition(lab):
    key = lab.shape
    if key not in _PF:
        _PF[key] = q.Partition(lab)
    return _PF[key]


def kmeans(X, K, seed):
    return KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(X)


def embed(method, P, m, phi, sw, K):
    i, j = P.edges[:, 0], P.edges[:, 1]
    w = np.exp(-(m[i] - m[j]) ** 2 / (2 * sw ** 2))
    L = q.laplacian(P.n, P.edges, w)
    if method in ("QS", "QSGS"):
        return eigh(L + np.diag(phi), subset_by_index=[0, K - 1])[1]
    if method == "SCU":
        return eigh(L, subset_by_index=[0, K - 1])[1]
    deg = np.diag(L).copy()
    deg = np.maximum(deg, 1e-12)
    if method == "NCUT":
        return eigh(L, np.diag(deg), subset_by_index=[0, K - 1])[1]
    if method == "NJW":
        dh = 1 / np.sqrt(deg)
        U = eigh(dh[:, None] * L * dh[None, :], subset_by_index=[0, K - 1])[1]
        return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)
    raise ValueError(method)


def segment(method, P, m, phi, sw, K, seed):
    """Returns region labels and the solver time (eigensolver + k-means), in seconds."""
    t = time.perf_counter()
    if method == "QSGS":
        psi = eigh(q.laplacian(P.n, P.edges, np.exp(-(m[P.edges[:, 0]] - m[P.edges[:, 1]]) ** 2 / (2 * sw ** 2)))
                   + np.diag(phi), subset_by_index=[0, 0])[1][:, 0]
        r = (psi ** 2 > 1 / P.n).astype(int)
    else:
        r = kmeans(embed(method, P, m, phi, sw, K), K, seed)
    return r, time.perf_counter() - t


def features(im, lab):
    P = region_graph(im, lab)
    l = lab.ravel()
    m = np.bincount(l, im.ravel(), P.n) / P.cnt
    g2 = (P.Sx @ im.ravel()) ** 2 + (P.Sy @ im.ravel()) ** 2
    g2m = np.bincount(l, g2, P.n) / P.cnt
    return P, m, g2m


def tune_job(path):
    im = q.load_gray(path)
    gts = gt_list(path)
    lab = superpixels(im)
    P, m, g2m = features(im, lab)
    res = {}
    for sw in SWS:
        for K in KS:
            for meth in ("SCU", "NCUT", "NJW"):
                r, _ = segment(meth, P, m, None, sw, K, SEED)
                res[f"{meth}|{sw}|{K}|0"] = metrics(r[lab], gts)
            for lam in LAMS:
                r, _ = segment("QS", P, m, lam * g2m, sw, K, SEED)
                res[f"QS|{sw}|{K}|{lam}"] = metrics(r[lab], gts)
        for lam in LAMS:
            r, _ = segment("QSGS", P, m, lam * g2m, sw, 2, SEED)
            res[f"QSGS|{sw}|2|{lam}"] = metrics(r[lab], gts)
    for sc in FH_SCALES:
        res[f"FH|{sc}|0|0"] = metrics(felzenszwalb(im, scale=sc, sigma=0.8, min_size=200), gts)
    return os.path.basename(path)[:-4], res


def test_job(args):
    idx, path, best = args
    im = q.load_gray(path)
    gts = gt_list(path)
    rows = []
    for si, s in enumerate((0.0, 0.02, 0.05, 0.1)):
        for rep in range(3 if s > 0 else 1):
            rng = np.random.default_rng([SEED, idx, si, rep])
            imn = im + rng.normal(0, s, im.shape) if s > 0 else im
            t = time.perf_counter()
            lab = superpixels(imn)
            P, m, g2m = features(imn, lab)
            t_sp = time.perf_counter() - t
            for name, (meth, sw, K, lam) in best.items():
                if meth == "FH":
                    t = time.perf_counter()
                    seg = felzenszwalb(imn, scale=sw, sigma=0.8, min_size=200)
                    dt = time.perf_counter() - t
                    nseg = int(seg.max()) + 1
                else:
                    r, dt = segment(meth, P, m, lam * g2m, sw, K, SEED + rep)
                    seg = r[lab]
                    nseg = int(len(np.unique(r)))
                pri, vi, cov = metrics(seg, gts)
                cert = {}
                if os.environ.get("CERT") == "1" and meth == "QSGS" and s > 0:
                    Pf = _full_partition(lab)
                    opn = q.operator(Pf, imn, lam, sw)
                    evn, Vn, _ = q.ground(opn["H"])
                    cert = q.post_bounds(Pf, opn, evn, Vn, lam, s, sw=sw)
                    cert = {k: float(v) for k, v in cert.items()}
                rows.append(dict(img=os.path.basename(path)[:-4], sigma=s, rep=rep, method=name, PRI=pri, VI=vi,
                                 COV=cov, t_solve=dt, t_sp=t_sp, n_sp=P.n, nseg=nseg, seg=None, **cert))
                rows[-1]["_seg"] = seg  # kept only in-process for the stability metric
    # stability: VI between noisy output and the clean output of the same method
    clean = {r["method"]: r["_seg"] for r in rows if r["sigma"] == 0}
    for r in rows:
        r["VI_clean"] = metrics(r["_seg"], [clean[r["method"]]])[1]
        del r["_seg"], r["seg"]
    return rows


if __name__ == "__main__":
    mode, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    nw = int(os.environ.get("NW", "6"))
    t0 = time.time()
    if mode == "tune":
        paths = q.bsds_list("train") + q.bsds_list("val")
        allres = {}
        with Pool(nw) as pool:
            for k, (name, res) in enumerate(pool.imap_unordered(tune_job, paths)):
                allres[name] = res
                if k % 25 == 0:
                    print(k, round(time.time() - t0), flush=True)
        json.dump(allres, open(os.path.join(out, "tune.json"), "w"))
        keys = next(iter(allres.values())).keys()
        mean = {k: np.mean([allres[n][k] for n in allres], 0).tolist() for k in keys}
        json.dump(mean, open(os.path.join(out, "tune_mean.json"), "w"), indent=0)
        best = {}
        for meth in ("QSGS", "QS", "SCU", "NCUT", "NJW", "FH"):
            cand = {k: v for k, v in mean.items() if k.split("|")[0] == meth}
            for kfix in ((2,) if meth not in ("QSGS", "FH") else ()):  # K = 2 variants for the binary comparison
                c2 = {k: v for k, v in cand.items() if k.split("|")[2] == str(kfix)}
                kb = max(c2, key=lambda k: c2[k][2])
                best[f"{meth}-K2"] = kb
            kb = max(cand, key=lambda k: cand[k][2])
            best[meth] = kb
        json.dump({n: [k.split("|")[0], float(k.split("|")[1]), int(k.split("|")[2]), float(k.split("|")[3])]
                   for n, k in best.items()}, open(os.path.join(out, "best.json"), "w"), indent=1)
        for n, k in best.items():
            print(n, k, np.round(mean[k], 4))
    else:
        best = json.load(open(os.path.join(sys.argv[3], "best.json")))
        paths = q.bsds_list("test")
        rows = []
        with Pool(nw) as pool:
            for k, r in enumerate(pool.imap_unordered(test_job, [(i, p, best) for i, p in enumerate(paths)])):
                rows += r
                if k % 20 == 0:
                    print(k, round(time.time() - t0), flush=True)
                    json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
        json.dump(rows, open(os.path.join(out, "rows.json"), "w"))
    print("done", round(time.time() - t0), "s", flush=True)
