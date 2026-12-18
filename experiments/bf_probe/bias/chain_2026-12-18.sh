#!/usr/bin/env bash
# Oskar's request 2026-12-18: finish block 2 (+ probes), then train the deep-chain-families model
# (local version of his sbatch command), then shut the PC down (15 min warning; cancel with: shutdown /a).
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"
R="C:/Users/oskwe/Desktop/Looped Transformers"
echo "start $(date)"
bash part2.sh & bash part2_bigvar.sh & wait
echo "block 2 training done $(date)"
(
  for r in antibf56/seed2 bigvar/seed0 bigvar/seed1 bigvar/seed2; do
    "$PY" "$R/scripts/export_weights.py" --checkpoint runs/$r/best.pt --out models/$r --run-id bias-${r/\//-} > /dev/null 2>&1
    NT=3 bash probe_model.sh models/$r/best.pt ${r/\//_} &
  done
  wait; touch results/PROBES_DONE_block2
) &
OUT_DIR="$R/checkpoints/mix_er_chain_8-48_seed2_$(date +%Y%m%d_%H%M%S)"
echo "mix run -> $OUT_DIR"
cd "$R/.claude/worktrees/mix-er-chain"
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
"$PY" -u scripts/train_fprm.py --data "$R/datasets/er_0_5_deep_chain_0_5_5000_eval1000_8-16_seed0" --out "$OUT_DIR" --device cuda \
    --dim 32 --pair-dim 8 --num-layers 2 --num-heads 4 --ff-activation relu --seed 2 \
    --epochs 20 --batch-size 8 \
    --max-iter 56 --eval-max-iter 56 --n-backwards 2 \
    --lr 0.001 --min-lr 1e-5 --lr-scheduler cosine --warmup-frac 0.1 --ema 0.999 \
    --fresh-train --graphs-per-epoch 5000 --train-n-min 8 --train-n-max 48 \
    --train-families er:0.5,deep_chain:0.5 --loss stablemax > "$R/logs/mix_er_chain_8-48_seed2_$(basename "$OUT_DIR" | sed 's/.*seed2_//').log" 2>&1
echo "mix run exit $? $(date)"
wait
echo "all done $(date); shutting down in 15 min"
powershell.exe -NoProfile -Command "shutdown.exe /s /t 900 /c 'Claude: training finished, shutting down in 15 min (cancel: shutdown /a)'"
