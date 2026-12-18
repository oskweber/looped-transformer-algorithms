#!/usr/bin/env bash
# Step 1 of the data-vs-architecture test (base architecture, anti-BF graphs, recipe of models/fprm_sssp
# but shortened: 12 epochs at budget 16, 10 epochs at budget 48-64). Runs all 6 in parallel on the GPU.
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"
mkdir -p runs logs
common="--data data_antibf --device cuda --dim 32 --pair-dim 8 --num-layers 1 --num-heads 4 --batch-size 8 --n-backwards 2 --lr 0.001 --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-max 24 --probe-every 0 --graphs-per-epoch 5000"
for s in 0 1 2; do
  "$PY" -u train.py $common --out runs/antibf16/seed$s --seed $s --epochs 12 --max-iter 16 --eval-max-iter 16 --iter-jitter 6 > logs/antibf16_seed$s.log 2>&1 &
  "$PY" -u train.py $common --out runs/antibf56/seed$s --seed $s --epochs 10 --max-iter 56 --eval-max-iter 56 --iter-jitter 8 > logs/antibf56_seed$s.log 2>&1 &
done
wait
echo ALL DONE
