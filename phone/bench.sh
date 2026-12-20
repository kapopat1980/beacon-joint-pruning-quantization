#!/data/data/com.termux/files/usr/bin/bash
# On-phone latency benchmark (run inside Termux).  Uses the official TensorFlow Lite / LiteRT benchmark_model binary.
# Produces latency_results.csv next to this script.  Takes roughly 10-30 minutes depending on the phone.
cd "$(dirname "$0")"
BIN=./benchmark_model
if [ ! -x "$BIN" ]; then
  echo "Downloading benchmark_model ..."
  curl -L -o "$BIN" https://storage.googleapis.com/tensorflow-nightly-public/prod/tensorflow/release/lite/tools/nightly/latest/android_aarch64_benchmark_model
  chmod +x "$BIN"
fi
OUT=latency_results.csv
echo "device,android,soc,file,threads,avg_us,std_us" > $OUT
DEV="$(getprop ro.product.manufacturer) $(getprop ro.product.model)"; AND="$(getprop ro.build.version.release)"; SOC="$(getprop ro.soc.model)"
for T in 1 4; do
  for f in models/*.tflite; do
    sleep 2   # let the CPU cool down a little between models
    LOG=$($BIN --graph="$f" --num_threads=$T --use_xnnpack=true --warmup_runs=30 --num_runs=300 2>&1)
    AVG=$(echo "$LOG" | grep -o "Inference (avg): [0-9.e+]*" | tail -1 | awk '{print $3}')
    STD=$(echo "$LOG" | grep -A3 "Inference timings" | grep -o "std=[0-9]*" | tail -1 | cut -d= -f2)
    if [ -z "$AVG" ]; then AVG=$(echo "$LOG" | grep -o "avg=[0-9.e+]*" | tail -1 | cut -d= -f2); fi
    echo "\"$DEV\",$AND,$SOC,$(basename $f),$T,$AVG,$STD" | tee -a $OUT
  done
done
echo "Done. Send the file $(pwd)/$OUT"
cp $OUT ~/storage/downloads/ 2>/dev/null && echo "Also copied to your Downloads folder."
