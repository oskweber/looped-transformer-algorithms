#!/usr/bin/env bash
# Block 2: budget 48-64 seed 2 with the full recipe, plus resume of any block-1 run that did not reach epoch 20.
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"
mkdir -p runs logs
common="--data data_antibf --device cuda --dim 32 --pair-dim 8 --num-layers 1 --num-heads 4 --batch-size 8 --n-backwards 2 --lr 0.001 --lr-scheduler cosine --ema 0.999 --fresh-train --train-n-max 24 --graphs-per-epoch 5000 --epochs 20 --probe-every 0"
[ -e runs/antibf56/seed2/last.pt ] && extra="--resume runs/antibf56/seed2/last.pt" || extra=""
if [ -n "$extra" ]; then
  "$PY" -u train.py --data data_antibf --device cuda --epochs 20 --probe-every 0 --eval-max-iter 56 --out runs/antibf56/seed2 $extra >> logs/antibf56_seed2.log 2>&1 &
else
  "$PY" -u train.py $common --out runs/antibf56/seed2 --seed 2 --max-iter 56 --eval-max-iter 56 --iter-jitter 8 > logs/antibf56_seed2.log 2>&1 &
fi
for r in antibf16/seed0 antibf16/seed1 antibf16/seed2 antibf56/seed0 antibf56/seed1; do
  if [ -e runs/$r/last.pt ] && ! grep -q "best checkpoint" logs/${r/\//_}.log; then
    budget=$([[ $r == antibf16* ]] && echo 16 || echo 56)
    "$PY" -u train.py --data data_antibf --device cuda --epochs 20 --probe-every 0 --eval-max-iter $budget --out runs/$r --resume runs/$r/last.pt >> logs/${r/\//_}.log 2>&1 &
  fi
done
wait
echo ALL DONE
