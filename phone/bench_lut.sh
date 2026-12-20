#!/data/data/com.termux/files/usr/bin/bash
# Part 1: per-layer latency table (single-layer INT8 models, 1 thread).  Part 2: packed-model unpack (load) cost.
# Writes lut_results.csv and pack_results.csv next to this script and copies both to Download.
cd "$(dirname "$0")"
BIN=../phone_kit/benchmark_model
[ -x "$BIN" ] || BIN=./benchmark_model
if [ ! -x "$BIN" ]; then
  echo "Downloading benchmark_model ..."
  curl -L -o ./benchmark_model https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
  chmod +x ./benchmark_model; BIN=./benchmark_model
fi
OUT=lut_results.csv
N=$(ls models/*.tflite | wc -l); i=0
if [ ! -f $OUT ]; then echo "file,threads,avg_us" > $OUT; fi
for f in models/*.tflite; do
  i=$((i+1)); b=$(basename $f)
  grep -q "^$b," $OUT && continue          # resume support
  LOG=$($BIN --graph="$f" --num_threads=1 --use_xnnpack=true --warmup_runs=20 --num_runs=100 2>&1)
  AVG=$(echo "$LOG" | grep -o "Inference (avg): [0-9.e+]*" | tail -1 | awk '{print $3}')
  [ -z "$AVG" ] && AVG=$(echo "$LOG" | grep -o "avg=[0-9.e+]*" | tail -1 | cut -d= -f2)
  echo "$b,1,$AVG" >> $OUT
  [ $((i % 25)) -eq 0 ] && echo "layer table: $i / $N"
done
echo "Layer table done."
echo "Part 2: packed-model loading test ..."
command -v clang >/dev/null || pkg install -y clang
clang -O3 -o pack_bench pack_bench.c && ./pack_bench pack_specs.txt 300 | tee pack_results.csv
echo "device,$(getprop ro.product.manufacturer) $(getprop ro.product.model),$(getprop ro.soc.model)" >> pack_results.csv
cp $OUT pack_results.csv ~/storage/downloads/ 2>/dev/null && echo "Copied lut_results.csv and pack_results.csv to Download."
echo "ALL DONE"
