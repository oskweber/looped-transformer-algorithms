#!/usr/bin/env bash
# probe_model.sh <weights.pt> <label>: full suite at T=64 into results/
cd "$(dirname "$0")"
PY="/c/Users/oskwe/Desktop/Looped Transformers/.venv/Scripts/python.exe"; R="C:/Users/oskwe/Desktop/Looped Transformers"
export T=${T:-64} NT=${NT:-2}
mkdir -p results
[ -s results/dvn_$2.json ] || "$PY" depth_vs_n.py "$R" "$1" "$2" > results/dvn_$2.json 2> results/dvn_$2.err
"$PY" pairs_x.py "$R" "$1" > results/pairs_$2.json 2> results/pairs_$2.err
"$PY" bfp.py "$R" "$1" "$2" > results/bfp_$2.json 2> results/bfp_$2.err
echo done $2
