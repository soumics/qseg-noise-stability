"""Summaries and paper figures from runs thm03 (bounds) and seg (benchmark). Figures in JPEG (300 dpi) and EPS.

Usage: python analyze.py bounds <thm_run_dir> <fig_dir>
       python analyze.py bench  <seg_test_run_dir> <fig_dir>
Writes <run_dir>/summary.json and prints the tables used in the paper.
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # validated categorical order
MK = ["o", "s", "^", "D", "v", "P"]
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6, "lines.linewidth": 1.4,
                     "axes.grid": True, "grid.color": "#dddddd", "grid.linewidth": 0.5, "legend.frameon": False,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "savefig.bbox": "tight"})
rng = np.random.default_rng(0)


def save(fig, d, name):
    os.makedirs(d, exist_ok=True)
    fig.savefig(os.path.join(d, name + ".jpeg"), dpi=300, pil_kwargs={"quality": 95})
    fig.savefig(os.path.join(d, name + ".eps"))
    plt.close(fig)


def boot_ci(per, B=2000):
    per = np.asarray(per)
    bs = per[rng.integers(0, len(per), (B, len(per)))].mean(1)
    return float(per.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def bounds(run, figd):
    R = json.load(open(os.path.join(run, "rows.json")))
    print("rows", len(R), "images", len(set(r["img"] for r in R)))
    parts = sorted(set(r["part"] for r in R))
    lams = sorted(set(r["lam"] for r in R))
    sigs = sorted(set(r["sigma"] for r in R))
    S = {}
    for p in parts:
        for l in lams:
            for s in sigs:
                r = [x for x in R if x["part"] == p and x["lam"] == l and x["sigma"] == s]
                if not r:
                    continue
                f = lambda k: np.array([x[k] for x in r], float)
                obs = f("tan_obs")
                ratio = lambda k: f(k) / np.maximum(obs, 1e-300)
                ok = np.array([x["E1"] and x["E2"] and x["E3"] and x["Ebar"] and x["Elow"] for x in r])
                S[f"{p}|{l}|{s}"] = dict(
                    N=len(r), n=float(np.median(f("n"))), gap=float(np.median(f("gap"))),
                    tan_obs=float(np.median(obs)),
                    fin2=float(np.mean(np.isfinite(f("tan2")))), finpost=float(np.mean(np.isfinite(f("tan_post")))),
                    info2=float(np.mean(f("tan2") <= 0.1)), infopost=float(np.mean(f("tan_post") <= 0.1)),
                    r2=float(np.median(ratio("tan2"))), r2q=[float(v) for v in np.percentile(ratio("tan2"), [25, 75])],
                    rold=float(np.median(ratio("tan_old"))), rpost=float(np.median(ratio("tan_post"))),
                    rpostq=[float(v) for v in np.percentile(ratio("tan_post"), [25, 75])],
                    viol2=int(np.sum(obs > f("tan2"))), violold=int(np.sum(obs > f("tan_old"))),
                    violpost=int(np.sum(obs > f("tan_post"))), events=float(np.mean(ok)),
                    hd_obs=float(np.mean(f("hd_obs"))), hd2=float(np.median(f("hd2"))),
                    hdpost=float(np.median(f("hd_post"))), hdold=float(np.median(f("hd_old"))),
                    hd2_lt50=float(np.mean(f("hd2") < 0.5)), viol_hd=int(np.sum(f("hd_obs") > f("hd2"))),
                    id_tan=float(np.max(f("id_tan"))), id_eig=float(np.max(f("id_eig"))),
                    eig_err=float(np.median(np.abs(f("deig") - f("first")))), eig2=float(np.median(f("eig2"))),
                    viol_eig=int(np.sum(np.abs(f("deig") - f("first")) > f("eig2"))),
                    first_share=float(np.median(np.abs(f("first")) / np.maximum(np.abs(f("deig")), 1e-300))))
    json.dump(S, open(os.path.join(run, "summary.json"), "w"), indent=0)
    tot = lambda k: sum(v[k] for v in S.values())
    print("violations tan2", tot("viol2"), "old", tot("violold"), "post", tot("violpost"), "hd", tot("viol_hd"),
          "eig", tot("viol_eig"), "of", tot("N"), "| events all-hold frac min", min(v["events"] for v in S.values()),
          "| identity max", max(v["id_tan"] for v in S.values()), max(v["id_eig"] for v in S.values()))
    for k, v in S.items():
        print(k, " ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}" for a, b in v.items()
                          if a in ("n", "gap", "tan_obs", "fin2", "info2", "r2", "rold", "rpost", "finpost",
                                   "hd_obs", "hd2", "hdpost", "hd2_lt50")))
    # Fig: bound / observed vs sigma, one panel per partition, lam = 1
    fig, axs = plt.subplots(1, len(parts), figsize=(7.0, 2.2), sharey=True)
    names = {"grid16": "16$\\times$16 blocks", "grid32": "32$\\times$32 blocks", "slic150": "SLIC (clean), 150"}
    for ax, p in zip(np.atleast_1d(axs), parts):
        for ci, (k, lab) in enumerate((("tan2", "Theorem 1"), ("tan_old", "Residual DK"),
                                       ("tan_post", "Certificate (Cor. 2)"))):
            med, lo, hi, xs = [], [], [], []
            for s in sigs:
                r = [x for x in R if x["part"] == p and x["lam"] == 1.0 and x["sigma"] == s]
                if not r:
                    continue
                v = np.array([x[k] for x in r]) / np.array([max(x["tan_obs"], 1e-300) for x in r])
                if np.mean(np.isfinite(v)) < 0.5:
                    continue
                v = np.where(np.isfinite(v), v, 1e12)
                xs.append(s)
                med.append(np.median(v))
                lo.append(np.percentile(v, 25))
                hi.append(np.percentile(v, 75))
            if xs:
                ax.plot(xs, med, color=C[ci], marker=MK[ci], ms=4, label=lab)
                ax.fill_between(xs, lo, hi, color=C[ci], alpha=0.15, lw=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(names.get(p, p), fontsize=8)
        ax.set_xlabel("noise level $\\sigma$")
    np.atleast_1d(axs)[0].set_ylabel("bound / observed $\\tan\\theta$")
    for ax in np.atleast_1d(axs):
        ax.set_xticks([0.005, 0.01, 0.02, 0.05])
        ax.set_xticklabels(["0.005", "0.01", "0.02", "0.05"])
        ax.minorticks_off()
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    save(fig, figd, "fig_bound_ratio")
    # Fig: mask bound vs lam (grid32), sigma = 0.01 and 0.02, with observed flips
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    for ci, s in enumerate((0.005, 0.01, 0.02)):
        for p, ls in (("grid32", "-"), ("grid16", "--")):
            y = [S.get(f"{p}|{l}|{s}", {}).get("hd2", np.nan) for l in lams]
            ax.plot(lams, y, ls, color=C[ci], marker=MK[ci], ms=4,
                    label=f"$\\sigma$={s}" if p == "grid32" else None)
    y = [S.get(f"grid32|{l}|0.02", {}).get("hd_obs", np.nan) for l in lams]
    ax.plot(lams, y, ":", color="#555555", marker="x", ms=4, label="observed, $\\sigma$=0.02")
    ax.set_xscale("log")
    ax.set_xlabel("potential weight $\\lambda$")
    ax.set_ylabel("flipped-region fraction")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(fontsize=7, loc="center right")
    save(fig, figd, "fig_mask_bound")


def bench(run, figd):
    R = json.load(open(os.path.join(run, "rows.json")))
    meths = ["QSGS", "QS-K2", "SCU-K2", "NCUT-K2", "NJW-K2", "QS", "SCU", "NCUT", "NJW", "FH"]
    sigs = sorted(set(r["sigma"] for r in R))
    imgs = sorted(set(r["img"] for r in R))
    per = {}
    for m in meths:
        for s in sigs:
            for k in ("PRI", "VI", "COV", "VI_clean", "t_solve", "nseg"):
                d = {}
                for x in R:
                    if x["method"] == m and x["sigma"] == s:
                        d.setdefault(x["img"], []).append(x[k])
                per[(m, s, k)] = np.array([np.mean(d[i]) for i in imgs])
    S = {}
    for (m, s, k), v in per.items():
        S[f"{m}|{s}|{k}"] = boot_ci(v) if k not in ("t_solve",) else (float(np.median(v)),) * 3
    # paired differences vs QS (multi-way) and QSGS (binary)
    for ref, others in (("QS", ("SCU", "NCUT", "NJW")), ("QSGS", ("QS-K2", "SCU-K2", "NCUT-K2", "NJW-K2"))):
        for o in others:
            for s in sigs:
                for k in ("COV", "PRI", "VI", "VI_clean"):
                    S[f"diff|{ref}-{o}|{s}|{k}"] = boot_ci(per[(ref, s, k)] - per[(o, s, k)])
    json.dump(S, open(os.path.join(run, "summary.json"), "w"), indent=0)
    for s in sigs:
        print("sigma", s)
        for m in meths:
            print(f"  {m:8s}", " ".join("%s %.3f [%.3f,%.3f]" % ((k,) + tuple(S[f"{m}|{s}|{k}"]))
                                        for k in ("PRI", "VI", "COV", "VI_clean")),
                  "t %.4f" % S[f"{m}|{s}|t_solve"][0])
    for k, v in S.items():
        if k.startswith("diff"):
            print(k, "%.4f [%.4f, %.4f]" % v)
    print("t_sp median %.3f s" % np.median([x["t_sp"] for x in R]), "n_sp mean %.1f" % np.mean([x["n_sp"] for x in R]))
    # Fig: covering vs sigma and stability vs sigma
    fig, axs = plt.subplots(1, 2, figsize=(3.5, 1.9))
    show = [("QSGS", "QS ground state (K=2)"), ("QS", "QS K-way"), ("NCUT", "Ncut K-way"),
            ("NJW", "NJW K-way"), ("SCU", "SC K-way"), ("FH", "FH")]
    for ci, (m, lab) in enumerate(show):
        for ax, k in zip(axs, ("COV", "VI_clean")):
            mu = [S[f"{m}|{s}|{k}"][0] for s in sigs]
            lo = [S[f"{m}|{s}|{k}"][1] for s in sigs]
            hi = [S[f"{m}|{s}|{k}"][2] for s in sigs]
            ax.plot(sigs, mu, color=C[ci], marker=MK[ci], ms=4, label=lab)
            ax.fill_between(sigs, lo, hi, color=C[ci], alpha=0.15, lw=0)
    axs[0].set_ylabel("segmentation covering")
    axs[1].set_ylabel("VI to the noise-free output")
    for ax in axs:
        ax.set_xlabel("noise level $\\sigma$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=6, bbox_to_anchor=(0.5, 1.17), handlelength=1.4,
               columnspacing=0.8)
    for ax in axs:
        ax.tick_params(labelsize=6)
        ax.yaxis.label.set_size(7)
        ax.xaxis.label.set_size(7)
    fig.subplots_adjust(wspace=0.45)
    save(fig, figd, "fig_benchmark")


if __name__ == "__main__":
    {"bounds": bounds, "bench": bench}[sys.argv[1]](sys.argv[2], sys.argv[3])
