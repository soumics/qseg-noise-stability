#!/usr/bin/env bash
# Reproduces every experiment of the paper. Run from the repository root, after placing BSDS500 in ./data
# (see README). Total time on 6 CPU cores: about 4-5 hours, dominated by the bound study.
# NW = number of worker processes (default 6). Results go to ./runs, figures to ./figures.
set -euo pipefail
NW=${NW:-6}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p runs figures

# --- Section VI-B: bounds against observed deviations (Table III, Fig. 3) ---
python src/thm02.py runs/bounds "$NW"
python src/analyze.py bounds runs/bounds figures        > runs/bounds.log
python src/slack.py runs/bounds                         > runs/bounds_slack.log
python src/gen_table_bounds.py runs/bounds              > runs/table3_rows.tex
SW=0.05 LAMS=1,3 PARTS=grid32,slic150 NIMG=100 python src/thm02.py runs/bounds_sw005 "$NW"
SW=0.3 LAMS=1 PARTS=grid16,grid32,slic150 NIMG=100 python src/thm02.py runs/bounds_dk "$NW"
python src/slack.py runs/bounds_dk                      > runs/bounds_dk.log

# --- Section VI-D: segmentation benchmark (Table II, Fig. 2) ---
NW=$NW python src/seg01.py tune runs/tune_a
NW=$NW SWS=0.01,0.015,0.02,0.03 KS=2,6,8,10,12,16 python src/seg01.py tune runs/tune_b
NW=$NW SWS=0.005,0.0075 KS=2,8,12,16 python src/seg01.py tune runs/tune_c
python src/merge_best.py runs/best runs/tune_a runs/tune_b runs/tune_c
NW=$NW python src/seg01.py test runs/test runs/best
python src/analyze.py bench runs/test figures           > runs/test.log

# fixed blocks (noise-independent partition) with the certificate of Corollary 2
NW=$NW PART=grid16 SWS=0.05,0.1,0.3 KS=2,4,8,12 python src/seg01.py tune runs/blocktune
for c in blocks16 blocks16_extra blocks32; do
  mkdir -p "runs/sel_$c" && cp "configs/best_$c.json" "runs/sel_$c/best.json"
done
NW=$NW PART=grid16 CERT=1 python src/seg01.py test runs/blk16 runs/sel_blocks16
NW=$NW PART=grid16 CERT=1 python src/seg01.py test runs/blk16b runs/sel_blocks16_extra
NW=$NW PART=grid32 CERT=1 python src/seg01.py test runs/blk32 runs/sel_blocks32
python src/blocks_summary.py runs/blk16 runs/blk16b runs/blk32 > runs/blocks.log
python src/gen_table_bench.py                           > runs/table2_rows.tex

# --- Section VI-C and Fig. 1 ---
python src/equi02.py runs/equi02                        > runs/equi02.log
python src/equi03.py runs/equi03                        > runs/equi03.log
python src/margin01.py runs/margin01                    > runs/margin01.log
python src/fig_overview.py figures
echo "done: logs in runs/, figures in figures/"
