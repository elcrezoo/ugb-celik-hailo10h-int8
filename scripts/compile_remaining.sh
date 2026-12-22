#!/bin/bash
# Compile the missing HEFs one at a time (memory: ~8 GB optimize, ~3 GB compile).
# Run inside WSL from the project root: bash scripts/compile_remaining.sh
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
# Bias Correction writes ~18 GB of cache to the working directory: keep it on
# the Linux disk, /mnt/c is far too slow for that.
WORK=~/hailo_work; mkdir -p "$WORK"
. ~/hailo_venv/bin/activate
export USER=${USER:-$(whoami)}
# CPU only, like s0/s1 (the DFC picks the GPU when nvidia-smi sees one; keep seeds comparable)
export CUDA_VISIBLE_DEVICES=""
for job in s1_mixed s1_clean s2_clean s2_mixed s0_clean s0_mixed; do
  seed=${job%_*}; seed=${seed#s}; calib=${job#*_}
  hef=$ROOT/hef/yolo11n_${job}.hef
  if [ -f "$hef" ]; then echo "skip $job (exists)"; continue; fi
  echo "=== $job start $(date +%T)"
  if [ -f "$ROOT/hef/yolo11n_${job}_quantized.har" ]; then
    (cd "$ROOT" && python scripts/hef_from_har.py yolo11n_${job}) || exit 1
  else
    (cd "$WORK" && python "$ROOT/scripts/compile_hef.py" --seeds $seed --calibs $calib) || exit 1
    rm -rf "$WORK"/bias_correction_cache_*
  fi
  echo "=== $job done $(date +%T)"
done
ls -la "$ROOT/hef"
