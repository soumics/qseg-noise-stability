"""Decomposition of the slack of Theorem 1 and other derived statistics from a thm run (rows.json); writes a log.
Usage: python slack.py <run_dir>  -> prints: event-failure rates, per (partition, sigma) at lam = 1: first-order tail
factor sigma*h / observed tan, median 1+rho/mu, median ||r||/gamma relative to the first-order term, certificate /
Theorem-1 ratio (all lam), informative fractions, fraction of pairs with a finite bound, first-order accuracy."""
import json
import os
import sys

import numpy as np

R = json.load(open(os.path.join(sys.argv[1], "rows.json")))
ok = lambda x: x["E1"] and x["E2"] and x["E3"] and x["Ebar"] and x["Elow"]
print("pairs", len(R), "any event failed: %.4f" % np.mean([not ok(x) for x in R]))
print("finite Theorem-1 bound: %.4f, finite certificate: %.4f" % (np.mean([np.isfinite(x["tan2"]) for x in R]),
                                                                   np.mean([np.isfinite(x["tan_post"]) for x in R])))
med = lambda v: float(np.median(v))
for p in sorted(set(x["part"] for x in R)):
    for s in sorted(set(x["sigma"] for x in R)):
        r = [x for x in R if x["part"] == p and x["lam"] == 1.0 and x["sigma"] == s]
        if not r:
            continue
        fin = [x for x in r if x["mu0"] > 0]
        print(p, s, "tail %.2f" % med([x["ylin"] / x["tan_obs"] for x in r]),
              "1+rho/mu %.2f" % med([1 + x["rho"] / x["mu0"] for x in fin]),
              "rL/gamma/ylin %.2f" % med([x["rL"] / x["gap"] / x["ylin"] for x in r]),
              "first_share %.6f" % med([x["first_share"] if "first_share" in x else np.nan for x in r]),
              "dk_oracle/obs %s" % ("%.0f" % med([x["dk_oracle"] / x["sin_obs"] for x in r]) if "dk_oracle" in r[0] else "n/a"),
              "dk_oracle %s" % ("%.3g" % med([x["dk_oracle"] for x in r]) if "dk_oracle" in r[0] else "n/a"))
    for l in sorted(set(x["lam"] for x in R)):
        q = [x["tan_post"] / x["tan2"] for x in R if x["part"] == p and x["lam"] == l
             and np.isfinite(x["tan_post"]) and np.isfinite(x["tan2"])]
        print(p, "lam", l, "cert/Thm1 range of medians over sigma:",
              [round(med([x["tan_post"] / x["tan2"] for x in R if x["part"] == p and x["lam"] == l and x["sigma"] == s
                          and np.isfinite(x["tan_post"]) and np.isfinite(x["tan2"])]), 1)
               for s in sorted(set(x["sigma"] for x in R))])
