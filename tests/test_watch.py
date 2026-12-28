from __future__ import annotations

import copy
import json
import re

import pytest

from sycophant.watch import DOWNLOADING, QUIET, SILENT, TAG, address, decide, find, main
from tests.conftest import DATA

NAME = "sycophant-test"
# The fields and types of a real record, 2026-12-20
BOX = {
    "id": "00000000-0000-0000-0000-000000000001",
    "instance_name": NAME,
    "status": "Active",
    "host_address": "192.0.2.1",
    "port_mappings": [[443, 60037], [22, 60035]],
    "virtual_machines": [{"ready": True, "state": "Running"}],
    "resource_info": {"cost_per_hour": 39.0},
    "tags": [TAG],
}
START = 1_000_000


def changed(**fields):
    return copy.deepcopy(BOX) | fields


def test_find_gives_our_box_among_others():
    others = [changed(instance_name="other", tags=["project:other"]), changed(instance_name=f"{NAME}-2")]
    assert find([*others, BOX], NAME) is BOX
    assert find(others, NAME) is None


@pytest.mark.parametrize("records", [[changed(tags=["project:other"])], [changed(tags=[])], [BOX, BOX]])
def test_find_refuses_a_box_that_may_not_be_ours(records):
    with pytest.raises(ValueError, match="should be one box"):
        find(records, NAME)


def test_address_of_a_ready_box():
    assert address(BOX) == ("192.0.2.1", 60035, 0.39)


@pytest.mark.parametrize("none", [[], None])
def test_a_box_with_an_address_of_its_own_lists_no_ports(none):
    assert address(changed(port_mappings=none)) == ("192.0.2.1", 22, 0.39)


@pytest.mark.parametrize(
    "fields",
    [
        {"status": "Initializing"},
        {"port_mappings": [[443, 60037]]},
        {"virtual_machines": [{"ready": False}]},
        {"virtual_machines": None},
    ],
)
def test_a_box_is_not_ready_without_each_of_these(fields):
    assert address(changed(**fields)) is None


def probe(at, age=0, rx=0, code="none", skew=0):
    return f"{START + at} now={START + at + skew} newest={START + at + skew - age} rx={rx} exit={code}"


def test_the_commands_of_the_box_script(tmp_path, monkeypatch, capsys):
    records, probes = tmp_path / "instances.json", tmp_path / "probes.log"
    probes.write_text(f"{probe(0)}\n{probe(60, code='0')}\n")

    def said(*args):
        monkeypatch.setattr("sys.argv", ["watch", *map(str, args)])
        main()
        return capsys.readouterr().out

    records.write_text(json.dumps([BOX]))
    assert said("find", records, NAME) == BOX["id"] + "\n"
    assert said("address", records, NAME) == "192.0.2.1 60035 0.39\n"
    assert said("decide", probes) == "finished\n"
    records.write_text("[]")
    # The script takes an empty line for no box, and an error for one that is not ready
    assert said("find", records, NAME) == "\n"
    with pytest.raises(SystemExit, match="not ready"):
        said("address", records, NAME)


def test_a_busy_box_is_left_alone():
    assert decide([probe(60 * i, age=30) for i in range(100)]) == "watching"


@pytest.mark.parametrize(("code", "word"), [("0", "finished"), ("1", "failed with exit code 1"), ("137", "137")])
def test_the_exit_code_decides_first(code, word):
    assert word in decide([probe(0), probe(9000, age=8000, code=code)])


def test_quiet_fires_at_its_limit():
    assert decide([probe(QUIET, age=QUIET - 1)]) == "watching"
    assert "nothing written" in decide([probe(QUIET, age=QUIET)])


def test_a_long_download_is_not_quiet():
    size = DOWNLOADING
    loading = [probe(60 * i, age=60 * i, rx=size * i) for i in range(1, 60)]
    assert decide(loading) == "watching"
    # It stalls: the last bytes came at minute 59
    stalled = [*loading, *(probe(60 * i, age=60 * i, rx=size * 59 + 1000 * i) for i in range(60, 75))]
    assert "nothing written" in decide(stalled)
    assert decide(stalled[:-1]) == "watching"


def test_a_slow_trickle_adds_up_to_a_download():
    slow = [probe(60 * i, age=60 * i, rx=DOWNLOADING // 10 * i) for i in range(1, 100)]
    assert decide(slow) == "watching"


def test_a_lost_connection_is_silent_not_quiet():
    lost = [probe(0), *(str(START + 60 * i) for i in range(1, SILENT // 60))]
    assert decide(lost) == "watching"
    assert "no answer" in decide([*lost, str(START + SILENT)])
    # Back after 19 minutes, having written all along
    assert decide([*lost, probe(SILENT, age=5)]) == "watching"


def test_a_box_that_never_answered():
    began = f"{START} offline"
    assert decide([began, str(START + SILENT - 1)]) == "watching"
    assert "no answer" in decide([began, str(START + SILENT)])


def test_a_laptop_without_network_ends_nothing():
    offline = [probe(0), *(f"{START + 60 * i} offline" for i in range(1, 300))]
    assert decide(offline) == "watching"
    # The network is back before the box answers, and the count of silence starts there
    assert decide([*offline, str(START + 60 * 299 + SILENT - 1)]) == "watching"
    assert "no answer" in decide([*offline, str(START + 60 * 299 + SILENT)])


def test_taking_over_after_hours_starts_afresh():
    assert decide([probe(0), f"{START + 9000} offline", f"{START + 9001} "]) == "watching"


def test_a_failure_before_the_network_went_still_counts():
    assert "exit code 1" in decide([probe(0, code="1"), f"{START + 60} offline"])


def test_the_two_clocks_may_differ():
    assert decide([probe(60, age=10, skew=-5000)]) == "watching"
    assert "nothing written" in decide([probe(60, age=QUIET, skew=5000)])


def test_a_broken_line_counts_as_no_answer():
    assert decide([probe(0), f"{START + 60} now=1 newest= rx=5 exit="]) == "watching"


def test_the_scripts_delete_no_file():
    for path in sorted((DATA.parent / "session").glob("*.sh")):
        code = "\n".join(line for line in path.read_text().splitlines() if not line.lstrip().startswith("#"))
        assert not re.search(r"\b(rm|rmdir|unlink|shred|truncate|mkfs)\b|-delete|--remove", code), path
