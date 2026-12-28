#!/usr/bin/env bash
# Packs the code, sends it to the box and starts it there. After a repair the same command goes on from the finished
# rows. Rows of an earlier box are sent along when their folders are named
set -euo pipefail

name="${1:?usage: session/send.sh NAME [FINISHED_RUN...]}"
shift
cd "$(dirname "$0")/.."
dest="results/box-$name"
ssh=(ssh -F "$dest/ssh_config")
read -r _ _ _ cards type command < "$dest/launched"

uv="$(command -v uv)"
mapfile -t data < <(.venv/bin/python -c "from sycophant.pins import SHA256; print(*(f'data/{n}' for n in SHA256), sep='\n')")
tar --sort=name --owner=0 --group=0 --numeric-owner --exclude=__pycache__ --transform='s,^,sycophant/,' \
    -czf "$dest/code.tar.gz" pyproject.toml sycophant session "${data[@]}" -C "$(dirname "$uv")" uv
sha="$(sha256sum "$dest/code.tar.gz" | cut -d' ' -f1)"
mv "$dest/code.tar.gz" "$dest/$sha.tar.gz"
echo "code of $(stat -c %s "$dest/$sha.tar.gz") bytes, $sha"
timeout 600 rsync -a --partial --timeout=180 -e "${ssh[*]}" "$dest/$sha.tar.gz" session/setup.sh box:box/
# What is on the box already is newer and stays. Claims, logs and checks that did not pass are left behind
for finished in "$@"; do
    timeout 1200 rsync -azm --ignore-existing --partial --timeout=180 -e "${ssh[*]}" --include='/*-chat/' --include='/*-plain/' \
        --include='/*/*.jsonl' --include='/*/prompts.sha256' --include='/prove/' --include='/prove/result.json' \
        --exclude='*' "$finished/" box:box/sycophant/results/run/
    echo "sent the rows of $finished"
done
timeout 60 "${ssh[@]}" box "setsid bash box/setup.sh $sha $cards $type $command >> box/setup.log 2>&1 < /dev/null &"
echo "started on the box"
