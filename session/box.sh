#!/usr/bin/env bash
# Runs on the laptop, rents the box and watches it. After an error the box stays up for a repair, sent with send.sh.
# The box ends when its results are verified, at the cap, or on `touch results/box-NAME/end`. Started again with the same
# name, it goes back to watching the same box
set -uo pipefail
trap '' HUP

usage="usage: session/box.sh NAME CAP_USD INSTANCE_TYPE run|prove|look|walks|cases|first|stages|rest [FINISHED_RUN...]"
name="${1:?$usage}"
cap="${2:?$usage}"
kind="${3:?$usage}"
command="${4:?$usage}"
finished=("${@:5}")
cd "$(dirname "$0")/.." || exit 2
if [ -z "${AWAKE:-}" ]; then
    exec env AWAKE=1 systemd-inhibit --what=sleep:idle:handle-lid-switch --who=sycophant \
        --why="a rented box is running" bash "$PWD/session/box.sh" "$@"
fi

dest="results/box-$name"
key="$HOME/.ssh/id_ed25519"
images=https://storage.googleapis.com/cloudrift-vm-disks
ssh=(ssh -F "$dest/ssh_config")
why="this script stopped" ending=""
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$dest/box.log"; }
watch() { .venv/bin/python -m sycophant.watch "$@"; }
listed() { rift instance list --json > "$dest/instances.json"; }
spent() { awk -v n="$(date +%s)" -v s="$started" -v r="$rate" 'BEGIN {printf "%.2f", (n - s) / 3600 * r}'; }
# The moment the cap is reached, less some seconds
before_cap() { awk -v s="$started" -v c="$cap" -v r="$rate" -v l="$1" 'BEGIN {printf "%d", s + c / r * 3600 - l}'; }

refuse() { echo "refusing: $*"; exit 2; }

[[ "$name" == sycophant-* ]] || refuse "the name must start with sycophant-"
[[ "$cap" =~ ^[0-9]+(\.[0-9]+)?$ ]] || refuse "the cap is a number of dollars, got $cap"
[[ "$kind" =~ ^(rtx49|l40s|v100-5-85)-.*\.([1-9]|1[0-6])$ ]] || refuse "not an RTX 4090, L40S or V100 32 GB type: $kind"
cards="${BASH_REMATCH[2]}"
[[ "$command" == run || "$command" == prove || "$command" == look || "$command" == walks || "$command" == cases || "$command" == first || "$command" == stages || "$command" == rest ]] || refuse "$usage"
for folder in "${finished[@]}"; do [ -d "$folder" ] || refuse "no folder $folder"; done
case "${BASH_REMATCH[1]}" in
    rtx49) type=4090 price=0.39 ;;
    l40s) type=L40S price=0.65 ;;
    v100-5-85) type=V100-SXM3 price=0.29 ;;
esac
# Spending is counted at this rate, and a box that CloudRift lists at more is ended before it starts
rate="$(awk -v n="$cards" -v p="$price" 'BEGIN {printf "%.2f", n * p}')"
mkdir -p "$dest" || exit 2
again=""
[ ! -f "$dest/started" ] || again=yes
listed || refuse "CloudRift does not answer"
taken="$(watch find "$dest/instances.json" "$name")" || refuse "that name is not ours alone"
if [ -n "$again" ]; then
    [ -n "$taken" ] || refuse "no box named $name is left, its results are in $dest"
else
    [ -z "$taken" ] || refuse "$name exists already as $taken"
fi
.venv/bin/python -c "from pathlib import Path; from sycophant.pins import SHA256, checked
for name in SHA256: checked(Path('data') / name)" || refuse "a data file is not the pinned one"

pull() {
    timeout 240 rsync -az --partial --timeout=60 -e "${ssh[*]}" \
        box:box/setup.log box:box/gpu.csv box:box/sycophant/results/run "$dest/" 2>> "$dest/errors.log"
}
finish() {
    trap '' INT TERM
    if [ -f "$dest/launched" ] && [ -z "$ending" ]; then
        say "NEEDS A LOOK: $why, and the box goes on unwatched. The same command goes back to watching it"
        return
    fi
    say "ending the box: $why"
    local missing=0 id
    while [ "$missing" -lt 3 ]; do
        if listed && id="$(watch find "$dest/instances.json" "$name")"; then
            if [ -n "$id" ]; then
                missing=0
                [ ! -f "$dest/launched" ] || pull || say "the last pull failed, the one before it is what there is"
                rift instance terminate "$id" --yes --wait 2>&1 | tee -a "$dest/box.log"
            else
                missing=$((missing + 1))
            fi
        else
            say "NOT ENDED YET, trying again. If this goes on, terminate $name in the CloudRift console"
        fi
        sleep 10
    done
    say "no box named $name is left, about \$$(spent) spent"
}
end() {
    ending=yes why="$1"
    exit "$2"
}
started="$(date +%s)"
[ -z "$again" ] || started="$(cat "$dest/started")" || exit 2
[ ! -f "$dest/launched" ] || read -r started rate cap cards type command < "$dest/launched" || exit 2
deadline="$(before_cap 300)"
trap finish EXIT
trap 'why="interrupted"; exit 130' INT TERM

end_if_due() {
    [ ! -f "$dest/end" ] || end "told to" 1
    [ "$(date +%s)" -lt "$deadline" ] || end "the cap of \$$cap is five minutes away" 1
}
way_in() {
    local where at port asked
    listed && where="$(watch address "$dest/instances.json" "$name" 2>> "$dest/errors.log")" || return 1
    read -r at port asked <<< "$where"
    awk -v r="$asked" -v t="$rate" 'BEGIN {exit !(r <= t)}' || end "it costs \$$asked an hour, not \$$rate" 1
    printf '%s\n' "Host box" "HostName $at" "Port $port" "User riftuser" "IdentityFile $key" "BatchMode yes" \
        "ConnectTimeout 20" "ServerAliveInterval 30" "ServerAliveCountMax 4" "StrictHostKeyChecking accept-new" \
        "UserKnownHostsFile $PWD/$dest/known_hosts" > "$dest/ssh_config"
    timeout 40 "${ssh[@]}" box "mkdir -p box/sycophant/results/run" 2>> "$dest/errors.log"
}

if [ -z "$again" ]; then
    say "renting $kind as $name at \$$rate an hour, cap \$$cap"
    echo "$started" > "$dest/started"
    rift instance rent --instance-type "$kind" --name "$name" --tag project:sycophant --with-public-ip \
        --image "$images/disks/github/ubuntu-noble-server-gpup-580-129-20260916-043401.img" \
        --cloudinit-url "$images/cloudinit/ubuntu-base.cloudinit" --ssh-public-key "$key.pub" 2>&1 | tee -a "$dest/box.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || end "the rent did not go through" 1
fi
if [ ! -f "$dest/launched" ]; then
    tries=0
    until way_in; do
        end_if_due
        tries=$((tries + 1))
        [ $((tries % 40)) -ne 0 ] || say "NEEDS A LOOK: no way in after $(($(date +%s) - started)) s"
        sleep 15
    done
    say "the box answers"
    minutes=$((($(before_cap 60) - $(date +%s)) / 60))
    timeout 60 "${ssh[@]}" box "sudo shutdown -P +$minutes" 2>&1 | tee -a "$dest/box.log"
    [ "${PIPESTATUS[0]}" -eq 0 ] || say "NEEDS A LOOK: it took no power-off time"
    echo "$started $rate $cap $cards $type $command" > "$dest/launched"
fi
if [ ! -f "$dest/sent" ]; then
    until bash session/send.sh "$name" "${finished[@]}" 2>&1 | tee -a "$dest/box.log"; [ "${PIPESTATUS[0]}" -eq 0 ]; do
        say "NEEDS A LOOK: the code did not reach the box, trying again"
        end_if_due
        sleep 20
    done
    touch "$dest/sent"
fi
say "watching $name until $(date -u -d "@$deadline" +%FT%TZ) at the latest"

probe="echo now=\$(date +%s) \
newest=\$(find box/setup.log box/sycophant/results/run -type f -printf '%T@\n' | sort -n | awk 'END {printf \"%d\", \$1}') \
rx=\$(awk 'NR > 2 && \$1 != \"lo:\" {s += \$2} END {printf \"%.0f\", s}' /proc/net/dev) exit=\$(cat box/EXIT)"
turn=1 errors=0
echo "$(date +%s) offline" >> "$dest/probes.log"
while true; do
    end_if_due
    asked="$(date +%s)"
    seen="$(timeout 60 "${ssh[@]}" box "$probe" 2>> "$dest/errors.log")"
    # No answer from CloudRift either means this laptop is offline, which says nothing about the box
    [ -n "$seen" ] || listed 2>> "$dest/errors.log" || seen=offline
    echo "$asked $seen" >> "$dest/probes.log"
    word="$(watch decide "$dest/probes.log")" || word="the decision itself broke"
    case "$word" in
        watching) say "\$$(spent) spent, watching" ;;
        finished)
            if pull && (cd "$dest/run" && sha256sum -c SHA256SUMS > ../verified.log); then
                end "finished, every hash agrees" 0
            fi
            say "NEEDS A LOOK: finished, but the pulled results do not match their hashes"
            ;;
        *) say "NEEDS A FIX: \$$(spent) spent, $word" ;;
    esac
    if [ $((turn % 5)) -eq 0 ]; then
        pull || say "a pull failed, the next is in five minutes"
        now="$(grep -c '^Traceback' "$dest/run/errors.log" 2>> "$dest/errors.log")"
        [ "${now:-0}" -le "$errors" ] || say "NEEDS A LOOK: $now errors in $dest/run/errors.log"
        errors="${now:-0}"
    fi
    turn=$((turn + 1))
    sleep 60
done
