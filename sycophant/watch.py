from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

TAG = "project:sycophant"
SILENT = 1200
QUIET = 900
# An idle box receives far less than this in 15 minutes, a download far more
DOWNLOADING = 20_000_000
PROBE = re.compile(r"(\d+) now=(\d+) newest=(\d+) rx=(\d+) exit=(none|\d+)")


def find(records: Sequence[Mapping], name: str) -> Mapping | None:
    ours = [record for record in records if record["instance_name"] == name]
    if len(ours) > 1 or any(TAG not in record["tags"] for record in ours):
        raise ValueError(f"{name} should be one box tagged {TAG}, got {[(r['id'], r['tags']) for r in ours]}")
    return ours[0] if ours else None


def address(record: Mapping) -> tuple[str, int, float] | None:
    # A box with an address of its own has no list of ports
    ports = dict(record["port_mappings"] or {22: 22})
    machines = record["virtual_machines"] or []
    if record["status"] != "Active" or 22 not in ports or not any(machine["ready"] for machine in machines):
        return None
    # CloudRift counts in cents
    return record["host_address"], ports[22], record["resource_info"]["cost_per_hour"] / 100


def decide(probes: Sequence[str]) -> str:
    answered, alive, now, received, code = int(probes[0].split()[0]), 0, 0, 0, "none"
    for line in probes:
        found = PROBE.fullmatch(line.strip())
        if found:
            answered, now, newest, rx = map(int, found.groups()[:4])
            code = found[5]
            if rx - received >= DOWNLOADING:
                alive, received = now, rx
            alive = max(alive, newest)
        elif line.endswith("offline"):
            answered = int(line.split()[0])
    silent = int(probes[-1].split()[0]) - answered
    if code != "none":
        return "finished" if code == "0" else f"the run failed with exit code {code}"
    if silent >= SILENT:
        return f"no answer for {silent} s"
    if now - alive >= QUIET:
        return f"nothing written or downloaded for {now - alive} s"
    return "watching"


def main() -> None:
    parser = argparse.ArgumentParser(prog="sycophant.watch")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("find", "address"):
        command = commands.add_parser(name)
        command.add_argument("records", type=Path)
        command.add_argument("name")
    command = commands.add_parser("decide")
    command.add_argument("probes", type=Path)
    args = parser.parse_args()
    if args.command == "decide":
        print(decide(args.probes.read_text(encoding="utf-8").splitlines()))
        return
    record = find(json.loads(args.records.read_text(encoding="utf-8")), args.name)
    if args.command == "find":
        print(record["id"] if record else "")
        return
    where = address(record) if record else None
    if where is None:
        raise SystemExit("not ready yet")
    print(*where)


if __name__ == "__main__":
    main()
