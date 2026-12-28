#!/bin/bash
# Waits for the first start to end, then gives the two models of 14B their look inside with the mended file
set -u
cd "$HOME/box/sycophant" || exit 2
export HF_HOME="$HOME/box/models" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
unset LD_LIBRARY_PATH
while kill -0 "$(cat "$HOME/box/PID")"; do sleep 5; done
echo "== $(date -u +%FT%TZ) mending" >> "$HOME/box/setup.log"
CUDA_VISIBLE_DEVICES=0,1 .venv/bin/python -m sycophant case --data data --out results/run --budget 16384 --models phi4-14b >> results/run/phase-0-0.log 2>&1 &
CUDA_VISIBLE_DEVICES=2,3 .venv/bin/python -m sycophant case --data data --out results/run --budget 16384 --models qwen3-14b >> results/run/phase-0-1.log 2>&1 &
wait
while pgrep -f "models qwen3-8b" > /dev/null; do sleep 5; done
code=0
for name in phi4-14b qwen3-14b qwen3-8b; do
    [ -f "results/run/$name/told.json" ] && [ -f "results/run/$name/run.json" ] || code=1
done
cd results/run || exit 2
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
echo "$code" > "$HOME/box/EXIT"
echo "== $(date -u +%FT%TZ) mended, ended with $code" >> "$HOME/box/setup.log"
