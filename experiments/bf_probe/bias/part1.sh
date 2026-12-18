#!/usr/bin/env bash
# Block 1 (<= 6 h): full models/fprm_sssp recipe (20 epochs, cosine, EMA 0.999, 5000 fresh graphs/epoch, n 8-24),
# base architecture, anti-BF graphs. Budget 16 (jitter 6) seeds 0-2 and budget 48-64 (56, jitter 8) seeds 0-1.
# Block 2: budget 48-64 seed 2 (part2.sh). Any run cut off can continue with --resume runs/.../last.pt.
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"
mkdir -p runs logs
common="--data data_antibf --device cuda --dim 32 --pair-dim 8 --num-layers 1 --num-heads 4 --batch-size 8 --n-backwards 2 --lr 0.001 --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-max 24 --graphs-per-epoch 5000 --epochs 20 --probe-every 0"
for s in 0 1 2; do
  "$PY" -u train.py $common --out runs/antibf16/seed$s --seed $s --max-iter 16 --eval-max-iter 16 --iter-jitter 6 > logs/antibf16_seed$s.log 2>&1 &
done
for s in 0 1; do
  "$PY" -u train.py $common --out runs/antibf56/seed$s --seed $s --max-iter 56 --eval-max-iter 56 --iter-jitter 8 > logs/antibf56_seed$s.log 2>&1 &
done
wait
echo ALL DONE
