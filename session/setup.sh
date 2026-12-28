#!/usr/bin/env bash
# Runs on the box: environment, then the run. After a repair it runs again and goes on from the finished rows
set -euo pipefail

usage="usage: setup.sh TARBALL_SHA256 CARDS CARD_TYPE run|prove|look|walks|cases|first|stages|rest"
expected="${1:?$usage}"
cards="${2:?$usage}"
type="${3:?$usage}"
command="${4:?$usage}"
# 20 models take 288 GB, the one of the proof 6
case "$command" in
    run) need=330 ;;
    prove) need=30 ;;
    # Four models, 50 GB of weights
    look) need=90 ;;
    # Two models of 30 GB and two of 65 GB
    walks) need=260 ;;
    # Five models, 210 GB of weights
    cases) need=280 ;;
    # Three models, 80 GB of weights
    first) need=120 ;;
    # Six models, 95 GB of weights
    stages) need=140 ;;
    # Six models of 7 and 8B and two of 32B, 225 GB of weights
    rest) need=280 ;;
    *) echo "$usage"; exit 2 ;;
esac
base="$HOME/box"
if [ -f "$base/PID" ]; then
    # What the last start left on the cards goes first: this script leads a process group of its own
    last="$(cat "$base/PID")"
    kill -KILL -- "-$last" || echo "nothing is left of the last start"
    while pgrep -g "$last"; do sleep 1; done
fi
echo $$ > "$base/PID"
echo none > "$base/EXIT"
trap 'echo $? > "$base/EXIT"' EXIT
echo "== $(date -u +%FT%TZ) setup"
# How busy each card is, for as long as the box lives
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv,noheader -l 10 >> "$base/gpu.csv" 2>&1 &

# An update that swaps the driver in the middle of the run would end it
for unit in apt-daily.timer apt-daily-upgrade.timer unattended-upgrades.service; do
    sudo systemctl stop "$unit" || echo "systemctl stop $unit exited $?"
done
mapfile -t packages < <(dpkg-query -W -f='${Package}\n' | grep -E '^(nvidia|libnvidia|cuda)')
[ "${#packages[@]}" -eq 0 ] || sudo apt-mark hold "${packages[@]}"
nvidia-smi
# Cards behind NVSwitch start only once this service runs
sudo systemctl start nvidia-fabricmanager || echo "systemctl start nvidia-fabricmanager exited $?"
free_gb="$(df --output=avail -B1G "$HOME" | awk 'NR == 2 {print $1}')"
echo "free: $free_gb GB, need $need"
[ "$free_gb" -ge "$need" ] || [ -f "$base/run-started" ]

echo "$expected  $base/$expected.tar.gz" | sha256sum -c -
tar -xzf "$base/$expected.tar.gz" -C "$base"
cd "$base/sycophant"
unset LD_LIBRARY_PATH
# One process per card: with every CPU core each they would get in each other's way
export HF_HOME="$base/models" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
./uv python install 3.11.15
[ -d .venv ] || ./uv venv --python 3.11.15 .venv
./uv pip install --python .venv/bin/python --require-hashes --torch-backend cu126 -r session/requirements-gpu.txt
.venv/bin/python - "$cards" "$type" <<'PY'
import sys

import torch

names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
print(torch.__version__, torch.version.cuda, names)
if len(names) != int(sys.argv[1]) or not all(sys.argv[2] in name for name in names):
    raise SystemExit(f"expected {sys.argv[1]} cards of type {sys.argv[2]}")
PY

echo "== $(date -u +%FT%TZ) $command"
touch "$base/run-started"
code=0
.venv/bin/python -m sycophant "$command" --out results/run || code=$?
cd results/run
find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS
echo "== $(date -u +%FT%TZ) ended with $code"
exit "$code"
