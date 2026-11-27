"""Merge several `seg01.py tune` runs and select one fixed setting per method by mean segmentation covering on the
training and validation images (separately for K = 2). Writes <out_dir>/best.json for `seg01.py test`.

Usage: python src/merge_best.py <out_dir> <tune_dir> [<tune_dir> ...]
"""
import json
import os
import sys

out, dirs = sys.argv[1], sys.argv[2:]
mean = {}
for d in dirs:
    mean.update(json.load(open(os.path.join(d, "tune_mean.json"))))  # key "method|sw|K|lam" -> [PRI, VI, COV]
best = {}
for meth in ("QSGS", "QS", "SCU", "NCUT", "NJW", "FH"):
    cand = {k: v for k, v in mean.items() if k.split("|")[0] == meth}
    if not cand:
        continue
    if meth not in ("QSGS", "FH"):
        c2 = {k: v for k, v in cand.items() if k.split("|")[2] == "2"}
        best[meth + "-K2"] = max(c2, key=lambda k: c2[k][2])
    best[meth] = max(cand, key=lambda k: cand[k][2])
os.makedirs(out, exist_ok=True)
sel = {n: [k.split("|")[0], float(k.split("|")[1]), int(k.split("|")[2]), float(k.split("|")[3])] for n, k in best.items()}
json.dump(sel, open(os.path.join(out, "best.json"), "w"), indent=1)
for n, k in best.items():
    print(f"{n:8s} {k:24s} PRI {mean[k][0]:.4f}  VI {mean[k][1]:.4f}  COV {mean[k][2]:.4f}")
