#!/usr/bin/env bash
# Full reproduction of the paper's experiments (CPU only; several hours on a 2-core machine).
set -e
cd "$(dirname "$0")/.."
export NT=${NT:-2}
for ds in sensor audio image; do
  for s in 0 1 2; do
    ABL=""; [ "$ds" != "image" ] && ABL="--ablate-all"
    python3 src/run.py  $ds $s $ABL          # FP32 training + all baselines + BEACON-KL (one-shot) variant
    python3 src/run2.py $ds $s --ablate-all  # BEACON (final) + its ablations, reusing the cached FP32 checkpoint
  done
  python3 src/proxy.py $ds 0                 # sensitivity-proxy correlation study (Fig. 5)
done
python3 src/latency.py                       # single-thread latency of compact models (Table 9)
python3 src/fig1.py                          # pipeline diagram (Fig. 1)
python3 src/analyze.py                       # summary.json + Figs. 2-6
