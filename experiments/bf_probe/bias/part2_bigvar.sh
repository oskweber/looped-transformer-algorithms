#!/usr/bin/env bash
# Hop-budget variant: base architecture, full recipe (20 epochs, cosine, EMA 0.999, 5000 fresh graphs/epoch),
# graphs n 8-200 from bigvar.py (per-graph weight distribution), loop length = hop depth of the batch. Seeds 0-2.
# A run that is cut off continues with: train_hops.py --data data_bigvar --device cuda --epochs 20 --probe-every 0 --out runs/bigvar/seedN --resume runs/bigvar/seedN/last.pt
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"
mkdir -p runs logs
for s in 0 1 2; do
  if [ -e runs/bigvar/seed$s/last.pt ]; then
    grep -q "^timing:" logs/bigvar_seed$s.log && continue
    "$PY" -u train_hops.py --data data_bigvar --device cuda --epochs 20 --probe-every 0 --out runs/bigvar/seed$s --resume runs/bigvar/seed$s/last.pt >> logs/bigvar_seed$s.log 2>&1 &
  else
    "$PY" -u train_hops.py --data data_bigvar --device cuda --dim 32 --pair-dim 8 --num-layers 1 --num-heads 4 --batch-size 8 --n-backwards 2 --lr 0.001 --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-min 8 --train-n-max 200 --graphs-per-epoch 5000 --epochs 20 --max-iter 16 --probe-every 0 --seed $s --out runs/bigvar/seed$s > logs/bigvar_seed$s.log 2>&1 &
  fi
done
wait
echo ALL DONE
