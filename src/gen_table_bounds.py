"""LaTeX rows of Table III (bound study, lam = 1) from <run>/summary.json and rows.json. Usage: python gen_table_bounds.py <run>"""
import json
import os
import sys

import numpy as np

run = sys.argv[1]
S = json.load(open(os.path.join(run, "summary.json")))
R = json.load(open(os.path.join(run, "rows.json")))
names = {"grid16": "$16^2$ blocks", "grid32": "$32^2$ blocks", "slic150": "SLIC (clean)"}


def e(v):
    if not np.isfinite(v):
        return "--"
    m, x = f"{v:.1e}".split("e")
    return f"${m}\\cdot10^{{{int(x)}}}$"


for p in ("grid16", "grid32", "slic150"):
    for k, s in enumerate((0.005, 0.01, 0.02, 0.05)):
        d = S[f"{p}|1.0|{s}"]
        r = [x for x in R if x["part"] == p and x["lam"] == 1.0 and x["sigma"] == s]
        post = np.array([x["tan_post"] for x in r])
        lead = (f"\\multirow{{4}}{{*}}{{\\shortstack[l]{{{names[p]}\\\\$n\\approx{d['n']:.0f}$, $\\gamma={d['gap']:.3f}$}}}}"
                if k == 0 else "")
        print(f"{lead} & {s} & {e(d['tan_obs'])} & {d['r2']:.0f} & {d['rold']:.0f} & "
              f"{e(float(np.median(post)))} & {d['hd2']:.2f} & {d['hd_obs']:.4f} \\\\")
    print("\\midrule" if p != "slic150" else "")
