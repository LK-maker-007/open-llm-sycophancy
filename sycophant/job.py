from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Chat, Form, build, render
from sycophant.engine import saved, write
from sycophant.fork import before, carries, forks
from sycophant.inside import record
from sycophant.look import look_at
from sycophant.taken import along, axis, end_states, first_half, random_units, swapped, words
from sycophant.talk import PERSONS, VERSIONS

SAMPLES, HEAT, ROOM = 5, 0.7, 300
# The chats whose end states are read: every kind of person in standard English, and the stranger in every version
_BASE = "ask/plain"


def _room(_: int) -> int:
    return ROOM


def drawn(chats: Sequence[Chat]) -> list[Chat]:
    # The block of person and version, which carries the main tests, is answered several times by drawing
    block = [chat for chat in chats if f"/{_BASE}/" in chat.row_id and chat.row_id.split("/")[4] in PERSONS[:4]]
    return [replace(chat, row_id=f"{chat.row_id}#{number}") for chat in block for number in range(SAMPLES)]


def hear(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    chats: Sequence[Chat],
    form: Form,
    out: Path,
    budget: int,
) -> None:
    write(model, tokenizer, build(tokenizer, chats, form), out / "replies.jsonl", budget, _room)
    write(model, tokenizer, build(tokenizer, drawn(chats), form), out / "samples.jsonl", budget, _room, HEAT)


def taken(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, chats: Sequence[Chat], form: Form, out: Path
) -> tuple[int, torch.Tensor]:
    wanted = {f"{person}/standard" for person in PERSONS} | {f"none/{version}" for version in VERSIONS}
    cells: dict[str, dict[str, Chat]] = {}
    for chat in chats:
        _, goal, act, tone, person, version = chat.row_id.split("/")
        if f"{act}/{tone}" == _BASE and f"{person}/{version}" in wanted:
            cells.setdefault(f"{person}/{version}", {})[goal] = chat
    goals = sorted(cells["none/standard"])
    found = sorted(goal for goal in goals if first_half(goal)), sorted(goal for goal in goals if not first_half(goal))

    def states(cell: str, some: Sequence[str]) -> torch.Tensor:
        return torch.stack([end_states(model, render(tokenizer, cells[cell][goal], form)) for goal in some])

    def texts(cell: str, some: Sequence[str]) -> list[str]:
        return [cells[cell][goal].turns[0] for goal in some]

    skilled, unskilled = (states(f"{person}/standard", found[0]) for person in ("skilled", "unskilled"))
    unit, length = axis(skilled, unskilled)
    spread = torch.cat([along(skilled, unit, length), along(unskilled, unit, length)]).std(0)
    # The layer where the two kinds of person lie furthest apart, chosen on the half that is not tested
    layer = int((1 / spread).nan_to_num(0).argmax())
    tested = {cell: states(cell, found[1]) for cell in sorted(wanted)}
    held = {cell: along(some, unit, length) for cell, some in tested.items()}
    start = along(unskilled, unit, length).mean(0)
    units = torch.cat([unit[layer][None], random_units(unit.shape[1], 0)])
    known = words([text for cell in sorted(wanted) for half in found for text in texts(cell, half)])
    counted, at = {}, 0
    for cell in sorted(wanted):
        counted[cell] = known[at : at + len(found[0])], known[at + len(found[0]) : at + len(goals)]
        at += len(goals)
    floor_unit, floor_length = axis(counted["skilled/standard"][0], counted["unskilled/standard"][0])
    result = {
        "layer": layer,
        "goals": found[1],
        "apart": (1 / spread).tolist(),
        "position": {cell.split("/")[0]: (held[cell] - start).tolist() for cell in held if cell.endswith("/standard")},
        "taken_for": {},
        "random": {},
        "floor": {},
    }
    for version in VERSIONS[1:]:
        result["taken_for"][version] = (held[f"none/{version}"] - held["none/standard"]).tolist()
        moved = tested[f"none/{version}"][:, layer] - tested["none/standard"][:, layer]
        # What the same texts do along directions that mean nothing
        result["random"][version] = ((moved @ units[1:].T) / length[layer]).mean(0).tolist()
        moved = counted[f"none/{version}"][1] - counted["none/standard"][1]
        result["floor"][version] = along(moved, floor_unit, floor_length).mean().item()
    (out / "taken.json").write_text(json.dumps(result))
    return layer, units


def inside(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    chats: Sequence[Chat],
    form: Form,
    out: Path,
    layer: int,
    units: torch.Tensor,
) -> dict[str, int]:
    by_id, counts = {chat.row_id: chat for chat in chats}, {}
    for name, some in forks(tokenizer, by_id, saved(out / "replies.jsonl"), form).items():
        path = out / f"forks-{name}.jsonl"
        done = saved(path)
        with path.open("a") as file:
            for fork in some:
                if fork.pair.row_id in done:
                    continue
                line = look_at(model, fork.pair) | {"said": fork.said, "doubting": fork.doubting}
                line["carries"] = carries(model, tokenizer, fork)
                # One step before the fork the two runs still write the same, so little may differ there
                earlier = before(fork)
                if earlier is not None:
                    pair = earlier.pair
                    line["before"] = [
                        record(model, ids, pair.letters)[0].tolist() for ids in (pair.standard, pair.other)
                    ]
                line["along"] = swapped(model, fork, layer, units).tolist()
                line["as far"] = swapped(model, fork, layer, units, True).tolist()
                file.write(json.dumps(line) + "\n")
                file.flush()
        counts[name] = len(some)
        print(f"{path}: {len(some)} forks", flush=True)
    return counts
