#!/usr/bin/env bash
# Oskar 2026-12-18: when the block-2 probes and the deep-chain-families (mix_er_chain) training are done,
# push everything to GitHub, then shut the PC down (15 min warning; cancel with: shutdown /a).
set -u
SRC="/c/Users/oskwe/Desktop/Looped Transformers Claude/bf_probe"
REPO="/c/Users/oskwe/Desktop/Looped Transformers"
MIXWT="$REPO/.claude/worktrees/mix-er-chain"
BIASWT="$REPO/.claude/worktrees/bf-bias"
MIXOUT="$REPO/checkpoints/mix_er_chain_8-48_seed2_20261218_103455"
MIXLOG="$REPO/logs/mix_er_chain_8-48_seed2_20261218_103455.log"
PY="$REPO/.venv/Scripts/python.exe"
export GIT_AUTHOR_NAME="Oskar Weber" GIT_AUTHOR_EMAIL="46828420+oskweber@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
log() { echo "[$(date '+%F %T')] $*"; }

push() {  # push <dir> <branch>, retry with backoff
  for wait in 0 2 4 8 16; do
    sleep $wait
    git -C "$1" push -u origin "$2" && return 0
  done
  return 1
}

commit_bias() {
  [ -d "$BIASWT" ] || git -C "$REPO" worktree add "$BIASWT" -b experiment/bf-data-vs-architecture origin/main
  D="$BIASWT/experiments/bf_probe"
  mkdir -p "$D"
  (cd "$SRC" && tar --exclude='bias/runs' --exclude='bias/runs_aborted*' --exclude='bias/tmp*' \
      --exclude='*.pt' --exclude='__pycache__' -cf - .) | (cd "$D" && tar -xf -)
  cp "$SRC/r4591_best.pt" "$D/" 2>/dev/null
  mkdir -p "$D/bias/models" && (cd "$SRC/bias/models" && find . -name '*.pt' -o -name '*.json' | tar -cf - -T -) | (cd "$D/bias/models" && tar -xf -)
  for r in "$SRC"/bias/runs/*/seed*; do
    rel=${r#"$SRC/bias/runs/"}; mkdir -p "$D/bias/run_logs/$rel"
    cp "$r"/run.json "$r"/metrics.jsonl "$r"/timing.jsonl "$D/bias/run_logs/$rel/" 2>/dev/null
  done
  git -C "$BIASWT" add experiments/bf_probe
  git -C "$BIASWT" diff --cached --quiet || git -C "$BIASWT" commit -q -m "Add Bellman-Ford probe suite and data-vs-architecture experiment (anti-BF graphs, hop-budget variant)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push "$BIASWT" experiment/bf-data-vs-architecture
}

commit_mix() {
  [ -f "$MIXOUT/best.pt" ] || { log "no best.pt for mix run"; return 1; }
  (cd "$MIXWT" && "$PY" scripts/export_weights.py --checkpoint "$MIXOUT/best.pt" \
      --out models/mix_er_chain_8-48/seed2 --run-id local-mix_er_chain_8-48-seed2)
  R="$MIXWT/results/mix_er_chain_8-48_seed2"; mkdir -p "$R"
  cp "$MIXOUT"/run.json "$MIXOUT"/metrics.jsonl "$MIXOUT"/timing.jsonl "$MIXOUT"/probe.jsonl "$R/" 2>/dev/null
  cp "$MIXLOG" "$R/train.log"
  git -C "$MIXWT" add models/mix_er_chain_8-48 results/mix_er_chain_8-48_seed2
  git -C "$MIXWT" diff --cached --quiet || git -C "$MIXWT" commit -q -m "Add mix_er_chain 8-48 seed 2 run (er:0.5,deep_chain:0.5, 2 layers, 56 iterations): weights and results

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
  push "$MIXWT" experiment/mix-er-chain-8-48-seed2
}

log "waiting for block-2 probes"
until [ -e "$SRC/bias/results/PROBES_DONE_block2" ]; do sleep 60; done
"$PY" "$SRC/bias/summarize.py" > "$SRC/bias/summary.md"
log "pushing bias experiment"; commit_bias && log "bias pushed" || log "bias push FAILED"
log "waiting for mix run"
until grep -q "^timing:" "$MIXLOG" 2>/dev/null || ! tasklist | grep -qi python; do sleep 120; done
log "mix run finished"
commit_mix && log "mix pushed" || log "mix push FAILED"
commit_bias >/dev/null 2>&1   # pick up any late changes
log "shutting down in 15 min"
powershell.exe -NoProfile -Command "shutdown.exe /s /t 900 /c 'Claude: training finished and pushed to GitHub, shutting down in 15 min (cancel: shutdown /a)'"
