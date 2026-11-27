"""Summary of the certified-pipeline benchmark (block partitions, certificate of Corollary 2 for the ground-state mask).
Usage: python blocks_summary.py <run_dir> [<run_dir> ...]  (seg06blk16 / seg06blk32)."""
import json
import os
import sys

import numpy as np

rng = np.random.default_rng(0)


def ci(v):
    v = np.asarray(v)
    b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1)
    return "%.3f [%.3f,%.3f]" % (v.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5))


for run in sys.argv[1:]:
    R = json.load(open(os.path.join(run, "rows.json")))
    print("==", run, len(R), "rows")
    for m in sorted(set(r["method"] for r in R)):
        for s in sorted(set(r["sigma"] for r in R)):
            r = [x for x in R if x["method"] == m and x["sigma"] == s]
            imgs = sorted(set(x["img"] for x in r))
            per = lambda k: [np.mean([x[k] for x in r if x["img"] == i]) for i in imgs]
            line = f"{m:11s} s={s:<5} COV {ci(per('COV'))} PRI {ci(per('PRI'))} VI0 {ci(per('VI_clean'))}"
            if "tan_post" in r[0]:
                tp = np.array([x["tan_post"] for x in r])
                hp = np.array([x["hd_post"] for x in r])
                line += (f" | cert finite {np.mean(np.isfinite(tp)):.2f} tan<=0.1 {np.mean(tp <= 0.1):.2f}"
                         f" median tan {np.median(tp):.3g} mask-cert<0.5 {np.mean(hp < 0.5):.2f} median {np.median(hp):.2f}")
            print(line)
