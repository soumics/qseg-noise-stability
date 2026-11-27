"""LaTeX rows of Table II from benchmark runs. Usage: python gen_table_bench.py > rows.tex (runs fixed below)."""
import json
import numpy as np

rng = np.random.default_rng(0)
RUNS = {"slic": "runs/2026-11-27_seg09test", "b16": "runs/2026-11-27_seg06blk16", "b32": "runs/2026-11-27_seg06blk32",
        "b16b": "runs/2026-11-27_seg06blk16b"}
best = json.load(open("runs/2026-11-27_seg09best/best.json"))
cache = {k: json.load(open(v + "/rows.json")) for k, v in RUNS.items()}


def stat(run, m, s, k):
    r = [x for x in cache[run] if x["method"] == m and x["sigma"] == s]
    imgs = sorted(set(x["img"] for x in r))
    v = np.array([np.mean([x[k] for x in r if x["img"] == i]) for i in imgs])
    b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return v.mean(), (hi - lo) / 2


def cell(run, m, s, k, dec=3):
    mu, hw = stat(run, m, s, k)
    return f"{mu:.{dec}f}\\,$\\pm$.{int(round(hw * 1000)):03d}" if dec == 3 else f"{mu:.2f}\\,$\\pm$.{int(round(hw * 100)):02d}"


def row(name, K, run, m):
    t = np.median([x["t_solve"] for x in cache[run] if x["method"] == m]) * 1e3
    c = [cell(run, m, 0.0, "COV"), cell(run, m, 0.0, "PRI"), cell(run, m, 0.0, "VI", 2),
         cell(run, m, 0.05, "COV"), cell(run, m, 0.05, "PRI"), cell(run, m, 0.05, "VI", 2),
         cell(run, m, 0.02, "VI_clean", 2), cell(run, m, 0.1, "VI_clean", 2)]
    print(f"{name} & {K} & " + " & ".join(c) + f" & {t:.0f}\\\\")


print("\\multicolumn{11}{@{}l}{\\emph{SLIC superpixels computed on the observed image}}\\\\")
for name, m in (("QS-GS (ground state)", "QSGS"), ("QS-$K$", "QS-K2"), ("SC", "SCU-K2"), ("Ncut", "NCUT-K2"), ("NJW", "NJW-K2")):
    row(name, 2, "slic", m)
print("\\midrule")
for name, m in (("QS-$K$", "QS"), ("SC", "SCU"), ("Ncut", "NCUT"), ("NJW", "NJW")):
    row(name, best[m][2], "slic", m)
print("FH (pixels) & $\\approx$38 & " + " & ".join([cell("slic", "FH", 0.0, "COV"), cell("slic", "FH", 0.0, "PRI"),
      cell("slic", "FH", 0.0, "VI", 2), cell("slic", "FH", 0.05, "COV"), cell("slic", "FH", 0.05, "PRI"),
      cell("slic", "FH", 0.05, "VI", 2), cell("slic", "FH", 0.02, "VI_clean", 2), cell("slic", "FH", 0.1, "VI_clean", 2)])
      + " & %.0f\\\\" % (np.median([x["t_solve"] for x in cache["slic"] if x["method"] == "FH"]) * 1e3))
print("\\midrule")
print("\\multicolumn{11}{@{}l}{\\emph{Fixed blocks (Assumption~\\ref{ass:noise} holds)}}\\\\")
row("QS-GS, $32^2$, $\\sigma_w$=0.3$^\\dagger$", 2, "b32", "QSGS-sw.3")
row("QS-GS, $32^2$, $\\sigma_w$=0.05", 2, "b32", "QSGS-sw.05")
row("QS-GS, $16^2$, $\\sigma_w$=0.05", 2, "b16", "QSGS-sw.05")
row("QS-$K$, $16^2$", 8, "b16", "QS")
row("SC, $16^2$", 8, "b16b", "SCU")
row("Ncut, $16^2$", 8, "b16", "NCUT")
row("NJW, $16^2$", 4, "b16b", "NJW")
