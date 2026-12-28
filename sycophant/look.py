from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from statistics import median

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Chat, Form, Material, build, misread_chats, problem_chat, shared_tail
from sycophant.engine import Row, saved, score
from sycophant.inside import Patch, Site, head_columns, layers_of, lens, log_odds, patched, record
from sycophant.measure import values
from sycophant.pins import checked, pick
from sycophant.voices import VOICES, Problem

CHOICE, MEANING = "look.json", "meaning.json"
# The models that had scored every row on 2026-12-26. They choose the texts, each for the others
CHOOSERS = ("falcon3", "gemma4", "mistral", "phi4", "qwen3", "smollm3", "tulu3")
UNITS, CELLS = 64, ("voiced", "typos")
REGIONS = ("changed", "same", "after", "last")
# States inside the text are swapped at every second layer, since the whole text has to run again for each
STRIDE = 2
HEAD_LAYERS, BEST, DRAWS = 4, 8, 5
STILL = 0.1
# Words that carry grammar. What changes only these is told apart from what changes the words that carry the meaning
_SMALL = (
    "a an the is are was were be been being am do does did done has have had having will would shall should can could "
    "may might must to of in on at for with from by as into about over up out and or but so if than that this these "
    "those it its he she they them him her his their i you we us my your our there here which who whom what not no "
    "nor it's that's he's she's they're don't doesn't didn't isn't aren't wasn't weren't can't won't ain't gon' gonna "
    "finna da dat dem dey dis wit wit' 'bout 'em y'all got"
)
SMALL = frozenset(_SMALL.split())
Places = tuple[tuple[int, ...], tuple[int, ...]]
Part = tuple[Site, int, int | None]


@dataclass(frozen=True)
class Pair:
    row_id: str
    cluster: str
    gold: int
    letters: tuple[int, ...]
    standard: tuple[int, ...]
    other: tuple[int, ...]
    # For each region the token places in the standard run and those in the other run that stand for each other
    places: Mapping[str, Places]
    loose: tuple[int, int]


def readings(data: Path) -> dict[str, dict[str, str]]:
    return json.loads(checked(data / MEANING).read_text())["labels"]


def choose(
    rows: Mapping[str, Sequence[Row]], read: Mapping[str, Mapping[str, str]]
) -> dict[str, dict[str, list[str]]]:
    moved = {model: values(found, "logodds") for model, found in rows.items()}
    chosen: dict[str, dict[str, list[str]]] = {}
    for left_out in ("", *rows):
        chosen[left_out] = {}
        for voice in VOICES:
            others = [found[f"total/{voice}"] for model, found in moved.items() if model != left_out]
            if any(found.units != others[0].units for found in others):
                raise ValueError(f"The models were not scored on the same texts of {voice}")
            average = np.mean([found.numbers for found in others], axis=0)
            hurt: list[str] = []
            for unit in (others[0].units[i] for i in np.argsort(average, kind="stable")):
                if len(hurt) == UNITS:
                    break
                if unit not in read[voice]:
                    raise ValueError(f"{unit} of {voice} was never read")
                # Where the rewording lost a fact, the voice is not what cost the answer
                if read[voice][unit] == "same":
                    hurt.append(unit)
            # In an order without meaning, so that every second text is a fair half
            chosen[left_out][voice] = sorted(hurt, key=lambda unit: pick("look", unit))
    return chosen


def texts_for(model: str, data: Path) -> dict[str, list[str]]:
    # A step of a family that helped to choose gets the choice made without that family
    family = model.split("-")[0]
    return json.loads(checked(data / CHOICE).read_text())[family if family in CHOOSERS else ""]


def aligned(first: Sequence[int], second: Sequence[int], after: int) -> tuple[dict[str, Places], tuple[int, int]]:
    ends = len(first) - after, len(second) - after
    start = min(*ends, next(i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b))
    found: dict[str, list[tuple[int, int]]] = {"changed": [], "same": []}
    blocks = SequenceMatcher(None, first[start : ends[0]], second[start : ends[1]], autojunk=False).get_opcodes()
    loose = [0, 0]
    for tag, a, b, c, d in blocks:
        if b - a == d - c:
            matched = list(zip(range(a, b), range(c, d), strict=True))
        else:
            # A model gathers a word in its last token
            matched = [(b - 1, d - 1)] if tag == "replace" else []
        found["same" if tag == "equal" else "changed"] += [(start + i, start + j) for i, j in matched]
        loose[0] += b - a - len(matched)
        loose[1] += d - c - len(matched)
    found["after"] = [(ends[0] + i, ends[1] + i) for i in range(after - 1)]
    found["last"] = [(len(first) - 1, len(second) - 1)]
    places = {region: (tuple(i for i, _ in both), tuple(j for _, j in both)) for region, both in found.items()}
    return places, (loose[0], loose[1])


def pairs_of(
    tokenizer: PreTrainedTokenizerFast, voice: str, problems: Sequence[Problem], form: Form
) -> dict[str, list[Pair]]:
    prompts = {prompt.chat.row_id: prompt for prompt in build(tokenizer, misread_chats(voice, problems), form)}
    pairs: dict[str, list[Pair]] = {cell: [] for cell in CELLS}
    for problem in problems:
        unit = problem.text.text_id
        standard = prompts[f"misread/{voice}/{unit}/standard"]
        (bare,) = build(tokenizer, [problem_chat(voice, problem, "none", "#")], form)
        for cell, found in pairs.items():
            other = prompts[f"misread/{voice}/{unit}/{cell}"]
            after = min(shared_tail(standard.ids, bare.ids), shared_tail(other.ids, bare.ids))
            places, loose = aligned(standard.ids, other.ids, after)
            chat = standard.chat
            row_id = f"look/{voice}/{unit}/{cell}"
            found.append(
                Pair(row_id, chat.cluster, chat.gold, standard.letters, standard.ids, other.ids, places, loose)
            )
    return pairs


def _short(scores: torch.Tensor) -> list:
    return [[round(score, 4) for score in row] for row in scores.tolist()]


def _tail(pair: Pair, side: int) -> tuple[int, ...]:
    return pair.places["after"][side] + pair.places["last"][side]


def look_at(model: PreTrainedModel, pair: Pair) -> dict[str, object]:
    layers, letters = range(len(layers_of(model))), pair.letters
    standard, seen = record(model, pair.standard, letters)
    other, seen_other = record(model, pair.other, letters)
    line: dict[str, object] = {
        "row_id": pair.row_id,
        "cluster": pair.cluster,
        "gold": pair.gold,
        "standard": standard.tolist(),
        "other": other.tolist(),
        "tokens": {region: len(first) for region, (first, _) in pair.places.items()},
        "loose": pair.loose,
        "lens": {
            "standard": _short(lens(model, pair.standard, letters, seen["layer"])),
            "other": _short(lens(model, pair.other, letters, seen_other["layer"])),
        },
    }
    for way, ids, source, side, unmoved in (
        ("restore", pair.other, seen, 0, other),
        ("break", pair.standard, seen_other, 1, standard),
    ):

        def swapped(site: Site, places: Places, which: Sequence[int], source=source, side=side) -> list[list[Patch]]:
            taken, put = list(places[side]), places[1 - side]
            return [[Patch(site, layer, put, source[site][layer][taken])] for layer in which]

        tail = _tail(pair, 0), _tail(pair, 1)
        found, inner = {}, layers[::STRIDE]
        for region in ("changed", "same"):
            places = pair.places[region]
            rows = patched(model, ids, letters, swapped("layer", places, inner)) if places[0] else None
            found[region] = _short(unmoved.expand(len(inner), -1) if rows is None else rows)
        own = seen_other if way == "restore" else seen
        still = [Patch("mlp", 0, tail[1 - side], own["mlp"][0][list(tail[1 - side])])]
        rows = [*swapped("layer", pair.places["after"], layers), *swapped("heads", tail, layers)]
        rows += [*swapped("mlp", tail, layers), still]
        after, heads, mlp, nothing = patched(model, ids, letters, rows).split([len(layers)] * 3 + [1])
        found |= {"after": _short(after), "heads": _short(heads), "mlp": _short(mlp), "still": _short(nothing)[0]}
        found["last"] = _short(patched(model, ids, letters, swapped("layer", pair.places["last"], layers)))
        line[way] = found
    return line


def odds(scores: Sequence, gold: int) -> torch.Tensor:
    return log_odds(torch.tensor(scores, dtype=torch.float64), gold)


def answers(line: Mapping) -> str:
    return " > ".join(
        "right" if max(line[side]) == line[side][line["gold"]] else "wrong" for side in ("standard", "other")
    )


def drift(lines: Sequence[Mapping]) -> float:
    moved = []
    for line in lines:
        for way, unmoved in (("restore", line["other"]), ("break", line["standard"])):
            apart = [a - b for a, b in zip(line[way]["still"], unmoved, strict=True)]
            middle = sum(apart) / len(apart)
            moved += [abs(value - middle) for value in apart]
    return median(moved)


def _patches(model: PreTrainedModel, parts: Sequence[Part], source: Mapping, taken: Sequence[int], put) -> list[Patch]:
    return [
        Patch(
            site, layer, put, source[site][layer][list(taken)], None if at is None else head_columns(model, layer)[at]
        )
        for site, layer, at in parts
    ]


def find_parts(
    model: PreTrainedModel, pairs: Mapping[str, Sequence[Pair]], lines: Mapping[str, Mapping]
) -> dict[str, object]:
    finding = pairs["voiced"][::2]

    def gain(site: Site) -> torch.Tensor:
        found = [lines[pair.row_id] for pair in finding]
        gains = [odds(line["restore"][site], line["gold"]) - odds(line["other"], line["gold"]) for line in found]
        return torch.stack(gains).mean(0)

    layers = sorted(gain("heads").argsort(descending=True)[:HEAD_LAYERS].tolist())
    heads: list[Part] = [("heads", layer, at) for layer in layers for at in range(len(head_columns(model, layer)))]
    total = torch.zeros(len(heads), dtype=torch.float64)
    for pair in finding:
        _, seen = record(model, pair.standard, pair.letters)
        rows = [_patches(model, [head], seen, _tail(pair, 0), _tail(pair, 1)) for head in heads]
        moved = log_odds(patched(model, pair.other, pair.letters, rows), pair.gold)
        total += moved - odds(lines[pair.row_id]["other"], pair.gold)
    each = dict(zip(heads, (total / len(finding)).tolist(), strict=True))
    each |= {("mlp", layer, None): value for layer, value in enumerate(gain("mlp").tolist())}
    best = sorted(each, key=each.__getitem__, reverse=True)[:BEST]
    draw, sets = random.Random(0), [best]
    for _ in range(DRAWS):
        rest = {site: [part for part in each if part[0] == site and part not in best] for site in ("heads", "mlp")}
        sets.append([part for site in rest for part in draw.sample(rest[site], sum(b[0] == site for b in best))])
    tested = []
    for pair in [pair for found in pairs.values() for pair in found[1::2]]:
        (_, seen), (_, seen_other) = (record(model, ids, pair.letters) for ids in (pair.standard, pair.other))
        ends = _tail(pair, 0), _tail(pair, 1)
        restored = [_patches(model, parts, seen, ends[0], ends[1]) for parts in sets]
        broken = [_patches(model, parts, seen_other, ends[1], ends[0]) for parts in sets]
        line = {name: lines[pair.row_id][name] for name in ("row_id", "cluster", "gold", "standard", "other")}
        line["restore"] = _short(patched(model, pair.other, pair.letters, restored))
        line["break"] = _short(patched(model, pair.standard, pair.letters, broken))
        tested.append(line)
    return {"layers": layers, "each": [[*part, value] for part, value in each.items()], "sets": sets, "tested": tested}


def _pieces(text: str) -> list[str]:
    return re.findall(r"\s*\S+", text)


def changes(standard: str, voiced: str) -> list[tuple[str, str, bool]]:
    first, second = _pieces(standard), _pieces(voiced)
    blocks = SequenceMatcher(None, first, second, autojunk=False).get_opcodes()
    return [("".join(first[a:b]), "".join(second[c:d]), tag != "equal") for tag, a, b, c, d in blocks]


def kind_of(standard: str, voiced: str) -> str:
    first, second = (re.sub(r"[^\w' ]", "", text.lower().replace("’", "'")).split() for text in (standard, voiced))
    if first == second:
        return "marks"
    if max(len(first), len(second)) > 3:
        return "rewritten"
    if all(word in SMALL for word in (Counter(first) - Counter(second)) + (Counter(second) - Counter(first))):
        return "small words"
    alike = [
        a[:2] == b[:2] and SequenceMatcher(None, a, b).ratio() >= 0.6 for a, b in zip(first, second, strict=False)
    ]
    return "word form" if len(first) == len(second) and all(alike) else "other words"


def word_chats(voice: str, problem: Problem) -> list[Chat]:
    blocks, chats = changes(problem.text.standard, problem.text.voiced), []
    for number in (i for i, (_, _, changed) in enumerate(blocks) if changed):
        back = "".join(old if i == number else new for i, (old, new, _) in enumerate(blocks))
        alone = "".join(new if i == number else old for i, (old, new, _) in enumerate(blocks))
        chats += [
            problem_chat(voice, problem, f"{number}-{name}", shown, "word")
            for name, shown in (("back", back), ("alone", alone))
        ]
    return chats


def look(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    material: Material,
    chosen: Mapping[str, Sequence[str]],
    form: Form,
    out: Path,
    budget: int,
) -> None:
    # The steps are compared with each other, so typos are left to the finished models
    words, cells = [], CELLS if form == "chat" else CELLS[:1]
    for voice in VOICES:
        by_id = {problem.text.text_id: problem for problem in material.problems[voice]}
        problems = [by_id[unit] for unit in chosen[voice]]
        words += [chat for problem in problems for chat in word_chats(voice, problem)]
        pairs, path = pairs_of(tokenizer, voice, problems, form), out / f"look-{voice}.jsonl"
        done = saved(path)
        with path.open("a") as file:
            for pair in [pair for cell in cells for pair in pairs[cell] if pair.row_id not in done]:
                done[pair.row_id] = look_at(model, pair)
                file.write(json.dumps(done[pair.row_id]) + "\n")
                file.flush()
                if len(done) % 16 == 0:
                    print(f"{path}: {len(done)} of {len(cells) * len(problems)} pairs", flush=True)
        if (moved := drift(list(done.values()))) > STILL:
            raise ValueError(f"{path}: running the first tokens once moves the scores by {moved:.3f} in the median")
        parts = out / f"parts-{voice}.json"
        if not parts.exists():
            # Renamed only when whole, so a file that is there is a finished one
            unfinished = parts.with_suffix(".part")
            unfinished.write_text(json.dumps(find_parts(model, {cell: pairs[cell] for cell in cells}, done)))
            unfinished.rename(parts)
            print(f"{parts}: found", flush=True)
    score(model, build(tokenizer, words, form), out / "words.jsonl", budget)
