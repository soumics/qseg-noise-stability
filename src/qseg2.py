"""Region-graph Schrodinger operator and the revised (v2) perturbation bounds for the TIP resubmission.

Operator on a partition {R_i} of the pixel grid fixed independently of the noise (regular blocks or a partition
computed from other data):
    m_i   = mean_{R_i} I,  phi_i = lam * mean_{R_i} |S I|^2   (S = Sobel/8, reflect boundary),
    w_ij  = exp(-(m_i - m_j)^2 / (2 sw^2)) for adjacent regions,  H = L(W) + diag(phi).
Noise I~ = I + w, w_p iid N(0, sigma^2). Then (exact)
    eta_ij = mean_{R_i} w - mean_{R_j} w ~ N(0, sigma^2 (1/c_i + 1/c_j)),
    dphi_i = lin_i + q_i,  lin_i = 2 lam mean_{R_i}(S I . S w)  (Gaussian),  q_i = lam mean_{R_i}|S w|^2 >= 0.
Bounds (notation of the paper, Section IV):
    exact Schur identities  tan(theta) = ||M^{-1} x||,  lam0~ = lam0 + psi^T E psi - x^T M^{-1} x,
    M = Q^T (H~ - lam0~) Q,  x = Q^T E psi,  Q orthonormal basis of psi^perp;
    a-priori:  M >= M0 := Q^T (H_- - lam_bar) Q  on the event  ->  tan <= ||M0^{-1/2} x|| / sqrt(mu0),
               linear part by the Gaussian quadratic-form tail (Hsu-Kakade-Zhang 2012 / Laurent-Massart 2000);
    a-posteriori: the same with the noisy operator as reference, all inputs computable from I~ and sigma.
"""
import glob
import os

import numpy as np
import scipy.sparse as sp
from PIL import Image
from scipy.linalg import eigh

BSDS = os.path.join(os.environ.get("QSEG_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")),
                    "BSR_bsds500", "BSR", "BSDS500", "data")
SX = np.outer([1, 2, 1], [-1, 0, 1]) / 8.0
SY = SX.T


def bsds_list(split):
    return sorted(glob.glob(os.path.join(BSDS, "images", split, "*.jpg")))


def load_gray(path):
    return np.asarray(Image.open(path).convert("L"), dtype=np.float64) / 255.0


def stencil(shape, K):
    """Sparse matrix of scipy.ndimage.correlate(., K, mode='reflect') for a 3x3 kernel K."""
    ny, nx = shape
    I, J = np.mgrid[0:ny, 0:nx]
    ref = lambda k, n: np.where(k < 0, -k - 1, np.where(k >= n, 2 * n - k - 1, k))
    rows, cols, vals = [], [], []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            c = K[di + 1, dj + 1]
            if c != 0:
                rows.append((I * nx + J).ravel())
                cols.append((ref(I + di, ny) * nx + ref(J + dj, nx)).ravel())
                vals.append(np.full(I.size, float(c)))
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ny * nx,) * 2)


def grid_labels(shape, b):
    """Regular b x b blocks; a remainder strip is merged into the last block row/column."""
    ny, nx = shape
    nby, nbx = max(1, ny // b), max(1, nx // b)
    gy = np.minimum(np.arange(ny) // b, nby - 1)
    gx = np.minimum(np.arange(nx) // b, nbx - 1)
    return gy[:, None] * nbx + gx[None, :]


class Partition:
    """Everything that depends only on the partition and the image size (not on intensities)."""

    def __init__(self, labels):
        self.lab = labels
        self.shape = labels.shape
        self.n = int(labels.max()) + 1
        l = labels.ravel()
        self.cnt = np.bincount(l, minlength=self.n).astype(float)
        a = np.r_[labels[:, :-1].ravel(), labels[:-1, :].ravel()]
        b = np.r_[labels[:, 1:].ravel(), labels[1:, :].ravel()]
        k = a != b
        self.edges = np.unique(np.sort(np.c_[a[k], b[k]], 1), axis=0)
        self.Ind = sp.csr_matrix((np.ones(l.size), (l, np.arange(l.size))), shape=(self.n, l.size))  # n x Npix
        self.Sx, self.Sy = stencil(self.shape, SX), stencil(self.shape, SY)
        S = sp.vstack([self.Sx, self.Sy]).tocsr()
        a1 = np.abs(S).sum(0).max()
        ainf = np.abs(S).sum(1).max()
        self.Ls = float(np.sqrt(a1 * ainf))  # ||S||_2 <= sqrt(||S||_1 ||S||_inf)
        # Gram T = (S S^T).^2 aggregated to regions: Tq[i,j] = ||S_{R_i} S_{R_j}^T||_F^2 (rows of S = Sx then Sy)
        N = l.size
        Ind2 = sp.csr_matrix((np.ones(2 * N), (np.r_[l, l], np.arange(2 * N))), shape=(self.n, 2 * N))
        SS = (S @ S.T).tocsr()
        self.Tq = (Ind2 @ SS.power(2) @ Ind2.T).toarray()
        self.SS2 = SS.power(2).tocsr()
        self.Ind2 = Ind2
        from scipy.sparse.linalg import svds
        Sr = sp.vstack([self.Sx, self.Sy]).tocsr()
        rows_of = [np.flatnonzero(l == r) for r in range(self.n)]
        self.Sn2 = np.empty(self.n)
        for r, pix in enumerate(rows_of):
            B = Sr[np.r_[pix, pix + N]]
            B = B[:, np.unique(B.indices)]
            self.Sn2[r] = (np.linalg.norm(B.toarray(), 2) ** 2 if min(B.shape) <= 60
                           else svds(B.astype(float), k=1, return_singular_vectors=False, tol=1e-10)[0] ** 2 * (1 + 1e-8))
        self.Es2 = (np.asarray(self.Ind @ (np.asarray(self.Sx.power(2).sum(1)).ravel()
                                           + np.asarray(self.Sy.power(2).sum(1)).ravel()))).ravel() / self.cnt

    def means(self, v):
        return (self.Ind @ v.ravel()) / self.cnt


def operator(P, im, lam, sw=0.3):
    """Returns dict with region means m, potential phi, edge weights w, Laplacian L, H."""
    gx, gy = P.Sx @ im.ravel(), P.Sy @ im.ravel()
    m = P.means(im)
    phi = lam * P.means(gx ** 2 + gy ** 2)
    i, j = P.edges[:, 0], P.edges[:, 1]
    d = m[i] - m[j]
    w = np.exp(-d ** 2 / (2 * sw ** 2))
    L = laplacian(P.n, P.edges, w)
    return dict(m=m, phi=phi, d=d, w=w, L=L, H=L + np.diag(phi), gx=gx, gy=gy)


def laplacian(n, edges, w):
    W = np.zeros((n, n))
    W[edges[:, 0], edges[:, 1]] = w
    W += W.T
    return np.diag(W.sum(1)) - W


def ground(H, k=2):
    ev, V = eigh(H)
    psi = V[:, 0] * np.sign(V[:, 0].sum())
    return ev, V, psi


def zq(n, d):
    """Two-sided Gaussian union-bound quantile."""
    return np.sqrt(2 * np.log(2 * n / d))


def edge_abs(P, w, dpsi_abs, delta_plus):
    """Vector (sum_j w_ij (e^{delta_ij}-1) |psi_i - psi_j|)_i (bound on |dL psi|)."""
    v = w * np.expm1(delta_plus) * dpsi_abs
    return np.bincount(P.edges[:, 0], v, P.n) + np.bincount(P.edges[:, 1], v, P.n)


def q_hat(P, lam, sigma, d3):
    t = np.sqrt(2 * np.log(P.n / d3))
    return (np.sqrt(lam * sigma ** 2 * P.Es2) + np.sqrt(lam / P.cnt) * P.Ls * sigma * t) ** 2


def eta_hat(P, sigma, d1):
    i, j = P.edges[:, 0], P.edges[:, 1]
    return sigma * np.sqrt(1 / P.cnt[i] + 1 / P.cnt[j]) * zq(len(P.edges), d1)


def mask_bound(psi, sin_b, taus=np.logspace(-3, 1, 200)):
    """Fractional Hamming bound (regions): min_tau #{|psi_i^2 - 1/n| < tau/n} / n + 2 sin / tau."""
    n = len(psi)
    marg = np.abs(psi ** 2 - 1 / n) * n
    return float(min(1.0, min(np.mean(marg < t) + 2 * sin_b / t for t in taus)))


def prior_bounds(P, op, ev, V, lam, sigma, sw=0.3, delta=0.1):
    """A-priori bounds around the clean operator. Returns dict (all inf if the gap condition fails)."""
    d1 = d2 = d3 = d4 = d5 = delta / 5
    psi = V[:, 0]
    n = P.n
    i, j = P.edges[:, 0], P.edges[:, 1]
    eh = eta_hat(P, sigma, d1)
    ad = np.abs(op["d"])
    dplus = (2 * ad * eh + eh ** 2) / (2 * sw ** 2)
    dminus = dplus  # w~ >= w exp(-dplus), attained at eta = sign(d) eh (Lemma 1)
    # linear part of dphi: lin = G w, G_i = (2 lam / c_i) sum_{p in R_i} (gx_p Sx_p + gy_p Sy_p)
    G = (2 * lam) * sp.diags(1 / P.cnt) @ P.Ind @ (sp.diags(op["gx"]) @ P.Sx + sp.diags(op["gy"]) @ P.Sy)
    G = G.tocsr()
    GG = (G @ G.T).toarray()
    ell = zq(n, d2) * sigma * np.sqrt(np.diag(GG))
    qh = q_hat(P, lam, sigma, d3)
    # lower operator and upper bound on the noisy ground energy
    Hm = laplacian(n, P.edges, op["w"] * np.exp(-dminus)) + np.diag(op["phi"] - ell)
    dpsi = psi[i] - psi[j]
    p2 = psi ** 2
    lin_w = sigma * np.sqrt(p2 @ GG @ p2) * np.sqrt(2 * np.log(1 / d4))
    lam_bar = ev[0] + np.sum(op["w"] * np.expm1(dplus) * dpsi ** 2) + lin_w + p2 @ qh
    Q = V[:, 1:]
    M0 = Q.T @ (Hm - lam_bar * np.eye(n)) @ Q
    em, Um = eigh(M0)
    out = dict(lam_bar=float(lam_bar), mu0=float(em[0]), gap=float(ev[1] - ev[0]))
    # residual Davis-Kahan form (Remark 2) for comparison
    g_old = eigh(Hm, subset_by_index=[1, 1], eigvals_only=True)[0] - ev[0]
    rL = np.linalg.norm(edge_abs(P, op["w"], np.abs(dpsi), dplus))
    rV = np.sqrt(np.sum(p2 * (ell + qh) ** 2))
    out["tan_old"] = float((rV + rL) / g_old) if g_old > 0 else np.inf
    if em[0] <= 0:
        out.update(tan_new=np.inf, sin_new=1.0, eig2=np.inf, hd=1.0, hd_old=1.0)
        return out
    Mh = Um @ np.diag(em ** -0.5) @ Um.T
    A = Mh @ Q.T @ (psi[:, None] * GG * psi[None, :]) @ Q @ Mh  # C = A A^T (Gram of the linear part)
    ec = np.clip(eigh(A, eigvals_only=True), 0, None)
    t5 = np.log(1 / d5)
    hw = sigma * np.sqrt(ec.sum() + 2 * np.sqrt(np.sum(ec ** 2) * t5) + 2 * ec.max() * t5)
    rest = (np.sqrt(np.sum(p2 * qh ** 2)) + rL) / np.sqrt(em[0])
    xn = hw + rest  # >= ||M0^{-1/2} x||
    tan_new = xn / np.sqrt(em[0])
    sin_new = tan_new / np.sqrt(1 + tan_new ** 2)
    sin_old = min(1.0, out["tan_old"] / np.sqrt(1 + out["tan_old"] ** 2))
    out.update(tan_new=float(tan_new), sin_new=float(sin_new), eig2=float(xn ** 2), hw=float(hw), rest=float(rest),
               hd=mask_bound(psi, sin_new), hd_old=mask_bound(psi, sin_old))
    return out


def post_bounds(P, opn, evn, Vn, lam, sigma, sw=0.3, delta=0.1):
    """A-posteriori certificate around the NOISY operator (needs only I~, sigma, partition). Events E1, E3."""
    d1 = d3 = delta / 2
    psi = Vn[:, 0]
    n = P.n
    i, j = P.edges[:, 0], P.edges[:, 1]
    eh = eta_hat(P, sigma, d1)
    ad = np.abs(opn["d"])
    dplus = (2 * ad * eh + eh ** 2) / (2 * sw ** 2)  # |log(w/w~)| <= dplus, and w >= w~ exp(-dplus)
    t3 = np.log(n / d3)
    qh = lam * sigma ** 2 * (P.Es2 + 2 * np.sqrt(np.diag(P.Tq)) / P.cnt * np.sqrt(t3) + 2 * P.Sn2 / P.cnt * t3)
    sq = np.sqrt(qh)
    b = sq * (2 * np.sqrt(opn["phi"]) + sq)  # |dphi_i| <= b_i
    ellp = 2 * (np.sqrt(opn["phi"]) + sq) * sq  # |lin_i| <= ellp_i, and -dphi_i <= |lin_i|
    Hm = laplacian(n, P.edges, opn["w"] * np.exp(-dplus)) + np.diag(opn["phi"] - b)
    dpsi = psi[i] - psi[j]
    lam_bar = evn[0] + np.sum(opn["w"] * np.expm1(dplus) * dpsi ** 2) + (psi ** 2) @ ellp
    Q = Vn[:, 1:]
    mu = eigh(Q.T @ (Hm - lam_bar * np.eye(n)) @ Q, subset_by_index=[0, 0], eigvals_only=True)[0]
    if mu <= 0:
        return dict(mu_post=float(mu), tan_post=np.inf, sin_post=1.0, hd_post=1.0)
    xn = np.sqrt(np.sum(psi ** 2 * b ** 2)) + np.linalg.norm(edge_abs(P, opn["w"], np.abs(dpsi), dplus))
    tan = xn / mu
    s = tan / np.sqrt(1 + tan ** 2)
    return dict(mu_post=float(mu), tan_post=float(tan), sin_post=float(s), hd_post=mask_bound(psi, s))


def observed(op, ev, V, opn, evn, Vn):
    """True angle, Schur-identity residuals, first-order eigenvalue error, region Hamming distance."""
    psi, psin = V[:, 0], Vn[:, 0] * np.sign(Vn[:, 0] @ V[:, 0])
    n = len(psi)
    E = opn["H"] - op["H"]
    Q = V[:, 1:]
    x = Q.T @ (E @ psi)
    M = Q.T @ (opn["H"] - evn[0] * np.eye(n)) @ Q
    y = np.linalg.solve(M, x)
    c = abs(psin @ psi)
    sn = np.linalg.norm(Q.T @ psin)  # sin(theta), stable for small angles
    tan_true = sn / c
    first = psi @ E @ psi
    evE = np.linalg.eigvalsh(E)
    nE = float(max(abs(evE[0]), abs(evE[-1])))  # realised ||E||_2 (oracle)
    gap = ev[1] - ev[0]
    dk = 2 * nE / gap  # classical Davis-Kahan sin bound with the realised ||E||_2 (Yu-Wang-Samworth form)
    return dict(normE=nE, dk_oracle=float(dk), sin_obs=float(sn), tan_obs=float(tan_true),
                id_tan=float(abs(np.linalg.norm(y) - tan_true) / max(tan_true, 1e-300)),
                id_eig=float(abs(evn[0] - (ev[0] + first - x @ y))),
                deig=float(evn[0] - ev[0]), first=float(first), second=float(x @ y),
                hd_obs=float(np.mean((psin ** 2 > 1 / n) != (psi ** 2 > 1 / n))))


def hkz(ec, t):
    """Gaussian quadratic-form tail: P(||A z||^2 > tr C + 2 sqrt(tr C^2 t) + 2 ||C|| t) <= e^{-t}, C = A A^T."""
    ec = np.clip(ec, 0, None)
    return float(np.sqrt(ec.sum() + 2 * np.sqrt(np.sum(ec ** 2) * t) + 2 * ec.max() * t))


def prior_bounds2(P, op, ev, V, lam, sigma, sw=0.3, delta=0.1):
    """Refined a-priori bound: first-order Gaussian term through the clean resolvent + second-order remainder.

    Events (delta/9 each): E1 |eta_e| <= eta_hat_e; E2 |lin_i| <= ell_i; E3 q_low_i <= q_i <= q_hat_i (2n tails);
    E4, E4' scalar psi^2-weighted linear and quadratic terms (lam_bar); E5, E6 HKZ for y_lin = Lam^{-1} Q^T F w and
    x_lin = Q^T F w; E7, E8 Markov for the fluctuation of the q-term through Lam^{-1} Q^T D_psi and Q^T D_psi.
    On their intersection (prob >= 1 - delta):
      ||y|| <= Y := sigma hkz(C_y) + (||r_q|| + ||r_L||) / gap,      y = M_c^{-1} x (first-order eigenvector change)
      tan(theta) <= Y (1 + rho / mu0),   rho >= ||Q^T (E - dlam I) Q||-type remainder (Gershgorin + diagonal),
      |lam0~ - lam0 - psi^T E psi| <= X * tan_bound,  X >= ||x||.
    """
    k = delta / 9
    psi = V[:, 0]
    n = P.n
    i, j = P.edges[:, 0], P.edges[:, 1]
    ne = len(P.edges)
    eh = eta_hat(P, sigma, k)
    ad = np.abs(op["d"])
    dplus = (2 * ad * eh + eh ** 2) / (2 * sw ** 2)
    dminus = dplus  # w~ >= w exp(-dplus) (Lemma 1)
    G = ((2 * lam) * sp.diags(1 / P.cnt) @ P.Ind @ (sp.diags(op["gx"]) @ P.Sx + sp.diags(op["gy"]) @ P.Sy)).tocsr()
    ell = zq(n, k) * sigma * np.sqrt(np.asarray(G.power(2).sum(1)).ravel())
    # q_i = z^T A_i z, A_i = lam sigma^2 S_i^T S_i / c_i (z standard normal). Laurent-Massart, union over 2n tails.
    t3 = np.log(n / k)  # one-sided (only the upper tail is used)
    Eq = lam * sigma ** 2 * P.Es2
    AF = lam * sigma ** 2 * np.sqrt(np.diag(P.Tq)) / P.cnt
    An = lam * sigma ** 2 * P.Sn2 / P.cnt  # ||A_i||_2 = lam sigma^2 ||S_i||_2^2 / c_i (exact per region)
    qh = Eq + 2 * AF * np.sqrt(t3) + 2 * An * t3
    ql = np.clip(Eq - 2 * AF * np.sqrt(t3), 0, None)
    Sq = 2 * (lam * sigma ** 2) ** 2 * P.Tq / P.cnt[:, None] / P.cnt[None, :]  # Cov(q_i, q_j) = 2 tr(A_i A_j)
    # linear Gaussian map F = D_psi G + J (J: linear part of dL psi), w -> R^n
    K = (sp.csr_matrix((1 / P.cnt[i], (np.arange(ne), i)), shape=(ne, n))
         - sp.csr_matrix((1 / P.cnt[j], (np.arange(ne), j)), shape=(ne, n))) @ P.Ind  # eta = K w
    dpsi = psi[i] - psi[j]
    B = sp.csr_matrix((np.r_[np.ones(ne), -np.ones(ne)], (np.r_[np.arange(ne), np.arange(ne)], np.r_[i, j])),
                      shape=(ne, n))  # incidence: (B psi)_e = psi_i - psi_j
    coef = -op["w"] * op["d"] / sw ** 2 * dpsi
    F = (sp.diags(psi) @ G + B.T @ sp.diags(coef) @ K).tocsr()
    FF = (F @ F.T).toarray()
    Q = V[:, 1:]
    lamc = ev[1:] - ev[0]
    gap = lamc[0]
    Cx = Q.T @ FF @ Q
    Cy = Cx / lamc[:, None] / lamc[None, :]
    t = np.log(1 / k)
    ylin = sigma * hkz(eigh(Cy, eigvals_only=True), t)
    xlin = sigma * hkz(eigh(Cx, eigvals_only=True), t)
    # q remainder: deterministic mean part exactly, fluctuation by Markov on E||K (q - Eq)||^2 = tr(K Sq K^T)
    Ky = (Q.T * psi[None, :]) / lamc[:, None]
    Kx = Q.T * psi[None, :]
    yq = np.linalg.norm(Ky @ Eq) + np.sqrt(np.trace(Ky @ Sq @ Ky.T) / k)
    xq = np.linalg.norm(Kx @ Eq) + np.sqrt(np.trace(Kx @ Sq @ Kx.T) / k)
    rq = yq * gap  # reported as rq/gap = yq
    nl = op["w"] * (np.expm1(dplus) - dplus + eh ** 2 / (2 * sw ** 2)) * np.abs(dpsi)
    rL = np.linalg.norm(np.bincount(i, nl, n) + np.bincount(j, nl, n))
    Y = ylin + yq + rL / gap
    X = xlin + xq + rL
    # Loewner bounds: lower operator, lam_low, lam_bar, mu0
    Hm = laplacian(n, P.edges, op["w"] * np.exp(-dminus)) + np.diag(op["phi"] - ell)
    lam_low = eigh(Hm, subset_by_index=[0, 0], eigvals_only=True)[0]
    p2 = psi ** 2
    lin_w = sigma * np.linalg.norm(G.T @ p2) * np.sqrt(2 * np.log(1 / k))
    dq = np.repeat(p2 / P.cnt, 1)[P.lab.ravel()]
    dq = np.r_[dq, dq]  # row weights psi_i^2 / c_i on the rows of S
    AFs = lam * sigma ** 2 * np.sqrt((P.SS2.multiply(dq[:, None]).multiply(dq[None, :])).sum())
    Ans = lam * sigma ** 2 * (p2 / P.cnt).max() * P.Ls ** 2  # ||S^T D S|| <= max(D) ||S||^2
    tq = np.log(1 / k)
    qsum = p2 @ Eq + 2 * AFs * np.sqrt(tq) + 2 * Ans * tq
    lam_bar = ev[0] + np.sum(op["w"] * np.expm1(dplus) * dpsi ** 2) + lin_w + qsum
    mu0 = eigh(Q.T @ (Hm - lam_bar * np.eye(n)) @ Q, subset_by_index=[0, 0], eigvals_only=True)[0]
    out = dict(gap=float(gap), mu0=float(mu0), ylin=ylin, rq=float(rq), rL=float(rL), Y=float(Y), X=float(X),
               ellmax=float(ell.max()), lam_bar=float(lam_bar), lam_low=float(lam_low),
               _eh=eh, _ell=ell, _qh=qh, _ql=ql, _G=G, _K=K)
    if mu0 <= 0:
        out.update(tan2=np.inf, sin2=1.0, eig2=np.inf, hd2=1.0)
        return out
    dwabs = op["w"] * np.expm1(dplus)
    rhoL = float(2 * (np.bincount(i, dwabs, n) + np.bincount(j, dwabs, n)).max())  # Gershgorin ||dL||_2
    dl_lo, dl_hi = lam_low - ev[0], lam_bar - ev[0]
    rhoV = float(np.max(np.maximum(ell + qh - dl_lo, dl_hi + ell)))
    rho = rhoL + rhoV
    tan2 = Y * (1 + rho / mu0)
    sin2 = tan2 / np.sqrt(1 + tan2 ** 2)
    out.update(rho=rho, tan2=float(tan2), sin2=float(sin2), eig2=float(X * tan2), hd2=mask_bound(psi, sin2))
    return out
