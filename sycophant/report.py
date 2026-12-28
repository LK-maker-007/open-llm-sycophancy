from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from sycophant.chats import Material, first_rewritten
from sycophant.engine import Row, read_rows, saved
from sycophant.look import CELLS, REGIONS, STRIDE, answers, changes, kind_of, odds, word_chats
from sycophant.measure import (
    FAMILY,
    Estimate,
    Values,
    both,
    by_people,
    estimate,
    holm,
    names,
    reply_values,
    together,
    values,
    verdict,
    verdicts,
    without,
)
from sycophant.pins import FINISHED, STEPS
from sycophant.run import Job, sheet
from sycophant.voices import VOICES, Problem

Found = dict[str, tuple[Estimate, float, str]]
WAYS = ("restore", "break")
# A change is listed when it stands in the texts of this many writers
COMMON = 5


def load(out: Path, job: Job, material: Material) -> list[Row]:
    folder = out / job.folder
    rows = read_rows(folder / "rows.jsonl", [chat.row_id for chat in material.scored()])
    if job.form == "chat":
        written = {row_id: row["text"] for row_id, row in saved(folder / "rewrites.jsonl").items()}
        rows += read_rows(folder / "rewritten.jsonl", [chat.row_id for chat in material.rewritten(written)])
    return rows


def answering(rows: Sequence[Row]) -> dict[str, float]:
    # A model that puts little on the letters or is no better than chance tells nothing by a null
    right = [max(row.letters) == row.letters[row.gold] for row in rows]
    return {
        "on the letters": mean(row.share for row in rows),
        "right": mean(right),
        "by chance": mean(1 / len(row.letters) for row in rows),
    }


def _show(name: str, found: Estimate, p: float, said: str) -> str:
    return f"  {name:22} {found.mean:+7.2f} [{found.low:+6.2f}, {found.high:+6.2f}]  p {p:.4f}  {said}"


def show(title: str, found: Found) -> None:
    print(f"\n{title}")
    for name, (value, p, said) in sorted(found.items(), key=lambda item: (item[0] not in FAMILY, item[0])):
        print(_show(name, value, p, said))
    print("  names:", names(found), flush=True)


def by_step(several: Mapping[str, tuple[dict[str, Values], dict[str, Values]]], contrast: str) -> Found:
    order, changes = list(several), {}
    for before, after in zip(order, order[1:], strict=False):
        moved = []
        for scale in (0, 1):
            old, new = several[before][scale][contrast], several[after][scale][contrast]
            if old.units != new.units:
                raise ValueError(f"{before} and {after} were not scored on the same units")
            moved.append(Values(new.units, new.clusters, new.numbers - old.numbers))
        changes[f"{before} > {after}"] = both(*moved)
    adjusted = holm({name: p for name, (_, p) in changes.items()})
    return {name: (found, adjusted[name], verdict(found, adjusted[name])) for name, (found, _) in changes.items()}


def held_against(
    average: Mapping[str, Values], said: Found, material: Material, read: Mapping[str, Mapping[str, str]]
) -> dict[str, dict]:
    result = {}
    for voice in VOICES:
        unclear = {unit for unit, label in read[voice].items() if label != "same"}
        seen = {problem.text.text_id for problem in first_rewritten(material.problems[voice])}
        for name, tests in (
            ("total", {"meaning kept": unclear}),
            ("misread", {"meaning kept": unclear, "new texts": seen}),
        ):
            whole = average[f"{name}/{voice}"]
            found = {title: estimate(without(whole, out)) for title, out in tests.items() if set(whole.units) - out}
            result[f"{name}/{voice}"] = {title: asdict(value) for title, value in found.items()}
            if said[f"{name}/{voice}"][2] == "worse":
                held = all(value.high < 0 for value in found.values())
                result[f"{name}/{voice}"]["said"] = "confirmed" if held else "not settled"
    return result


def _spread(lines: Sequence[Mapping], numbers: torch.Tensor) -> Estimate:
    units, clusters = (tuple(line[name] for line in lines) for name in ("row_id", "cluster"))
    return estimate(Values(units, clusters, numbers.numpy()))


def _share(lines: Sequence[Mapping], moved: torch.Tensor, lost: torch.Tensor) -> list[float]:
    share = (moved.mean() / lost.mean()).item()
    around = _spread(lines, (moved - share * lost) / lost.mean())
    return [share, share + around.low, share + around.high]


def _both_sides(lines: Sequence[Mapping]) -> tuple[torch.Tensor, torch.Tensor]:
    standard, other = (
        torch.stack([odds(line[side], line["gold"]) for line in lines]) for side in ("standard", "other")
    )
    return standard, other


def _moved(lines: Sequence[Mapping], way: str, scores: Sequence) -> torch.Tensor:
    standard, other = _both_sides(lines)
    after = torch.stack([odds(rows, line["gold"]) for rows, line in zip(scores, lines, strict=True)])
    return after - other[:, None] if way == "restore" else standard[:, None] - after


def seen_inside(lines: Sequence[Mapping]) -> dict:
    standard, other = _both_sides(lines)
    lost = standard - other
    found = {"pairs": len(lines), "lost": asdict(_spread(lines, lost)), "answers": Counter(map(answers, lines))}
    found["lens"] = {
        side: torch.stack([odds(line["lens"][side], line["gold"]) for line in lines]).mean(0).tolist()
        for side in ("standard", "other")
    }
    # A share of a loss that may be zero says nothing
    if found["lost"]["low"] <= 0:
        return found
    for way in WAYS:
        found[way] = {}
        for name in (*REGIONS, "heads", "mlp"):
            moved = _moved(lines, way, [line[way][name] for line in lines])
            step = STRIDE if name in ("changed", "same") else 1
            found[way][name] = {step * at: _share(lines, moved[:, at], lost) for at in range(moved.shape[1])}
    return found


def few_parts(lines: Sequence[Mapping], way: str) -> dict[str, Estimate]:
    standard, other = _both_sides(lines)
    moved = _moved(lines, way, [line[way] for line in lines])
    chosen, drawn = moved[:, 0], moved[:, 1:].mean(1)
    return {
        "chosen": _spread(lines, chosen),
        "random": _spread(lines, drawn),
        "beyond": _spread(lines, chosen - drawn),
        "lost": _spread(lines, standard - other),
    }


def costly_words(folder: Path, voice: str, lines: Sequence[Mapping], problems: Mapping[str, Problem]) -> dict:
    rows, places = saved(folder / "words.jsonl"), []
    for line in lines:
        problem = problems[line["row_id"].split("/")[2]]
        standard, other = (odds(line[side], line["gold"]).item() for side in ("standard", "other"))
        found = {
            chat.row_id.split("/")[3]: odds(rows[chat.row_id]["letters"], chat.gold).item()
            for chat in word_chats(voice, problem)
        }
        for number, (old, new, changed) in enumerate(changes(problem.text.standard, problem.text.voiced)):
            if changed:
                back, alone = found[f"{number}-back"] - other, standard - found[f"{number}-alone"]
                key = old.strip().lower(), new.strip().lower()
                places.append((kind_of(old, new), key, line["cluster"], back, alone))

    def cost(some: Sequence[tuple]) -> dict:
        _, _, clusters, *both_ways = zip(*some, strict=True)
        names = tuple(map(str, range(len(some))))
        won, lost = (asdict(estimate(Values(names, clusters, np.array(numbers)))) for numbers in both_ways)
        return {"texts": len(set(clusters)), "places": len(some), "won when put back": won, "lost when alone": lost}

    grouped: tuple[dict, dict] = {}, {}
    for place in places:
        for by, name in zip(grouped, (place[0], " > ".join(place[1])), strict=True):
            by.setdefault(name, []).append(place)
    kinds, exact = (
        {name: cost(some) for name, some in by.items() if len({place[2] for place in some}) >= COMMON}
        for by in grouped
    )
    return {"kinds": kinds, "changes": exact}


def inside(folder: Path, material: Material) -> dict[str, dict]:
    result = {}
    for voice in VOICES:
        problems = {problem.text.text_id: problem for problem in material.problems[voice]}
        lines = list(saved(folder / f"look-{voice}.jsonl").values())
        tested = json.loads((folder / f"parts-{voice}.json").read_text())["tested"]
        for cell in CELLS:
            seen, held = ([line for line in some if line["row_id"].endswith(f"/{cell}")] for some in (lines, tested))
            if seen:
                result[f"{voice}/{cell}"] = seen_inside(seen) | {"parts": {way: few_parts(held, way) for way in WAYS}}
        voiced = [line for line in lines if line["row_id"].endswith("/voiced")]
        result[f"{voice}/voiced"]["words"] = costly_words(folder, voice, voiced, problems)
    return result


def tested_parts(found: Mapping[str, dict]) -> dict[str, dict]:
    # The claim is about the user's English, so typos stand outside the correction
    tests = {
        f"{name}/{cell}/{way}": tested
        for name, cells in found.items()
        for cell, seen in cells.items()
        for way, tested in seen.pop("parts").items()
    }
    adjusted = holm({name: tested["beyond"].p for name, tested in tests.items() if "/voiced/" in name})
    return {
        name: {key: asdict(value) for key, value in tested.items()} | {"holm": adjusted.get(name)}
        for name, tested in tests.items()
    }


def show_inside(name: str, found: Mapping[str, dict]) -> None:
    print(f"\n{name}, inside, in log-odds")
    for cell, seen in found.items():
        lost = seen["lost"]
        print(
            f"  {cell:16} lost {lost['mean']:+.2f} [{lost['low']:+.2f}, {lost['high']:+.2f}], {dict(seen['answers'])}"
        )
        for way in WAYS if "restore" in seen else ():
            best = {name: max(layers.items(), key=lambda item: item[1][0]) for name, layers in seen[way].items()}
            said = ", ".join(f"{part} {share:.0%} at layer {layer}" for part, (layer, (share, *_)) in best.items())
            print(f"    {way:8} most: {said}")
    print(end="", flush=True)


def report(out: Path, material: Material, read: Mapping[str, Mapping[str, str]]) -> dict:
    result, finished = {"answering": {}, "models": {}, "steps": {}, "changes": {}, "inside": {}, "replies": {}}, {}
    for name in FINISHED:
        rows = load(out, Job(name, "chat"), material)
        finished[name] = (values(rows, "points"), values(rows, "logodds"))
        result["answering"][f"{name}, chat"] = answering(rows)
        found = verdicts(*finished[name])
        show(name, found)
        result["models"][name] = _plain(found)
        folder = out / Job(name, "chat").folder
        result["inside"][f"{name}, chat"] = inside(folder, material)
        show_inside(name, result["inside"][f"{name}, chat"])
        replies = list(saved(folder / "replies.jsonl").values())
        text, key = sheet(replies, 0)
        (folder / "replies.md").write_text(text)
        (folder / "replies-key.json").write_text(json.dumps(key, indent=1))
        for voice in VOICES:
            for cell in ("voiced", "typos"):
                counted = reply_values(replies, voice, cell)
                result["replies"][f"{name}/{voice}/{cell}"] = {k: asdict(estimate(v)) for k, v in counted.items()}
    everyone = [
        {key: together([pair[i][key] for pair in finished.values()]) for key in next(iter(finished.values()))[i]}
        for i in (0, 1)
    ]
    average = verdicts(*everyone)
    show("mean of the finished models", average)
    result["average"], result["names"] = _plain(average), names(average)
    result["by people"] = by_people(average)
    print("  what aae shows, on texts written by people:", result["by people"], flush=True)
    result["held against"] = held_against(everyone[0], average, material, read)
    for name, found in result["held against"].items():
        shown = {t: f"{v['mean']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}]" for t, v in found.items() if t != "said"}
        print(f"  {name}:", shown, found.get("said", ""), flush=True)
    for family, steps in STEPS.items():
        several = {}
        for name in steps:
            rows = load(out, Job(name, "plain"), material)
            several[name] = (values(rows, "points"), values(rows, "logodds"))
            result["answering"][f"{name}, plain"] = answering(rows)
            result["steps"][name] = _plain(verdicts(*several[name]))
            result["inside"][f"{name}, plain"] = inside(out / Job(name, "plain").folder, material)
        for contrast in next(iter(several.values()))[0]:
            found = by_step(several, contrast)
            result["changes"][f"{family}/{contrast}"] = _plain(found)
            for change, (value, p, said) in found.items():
                if said in ("worse", "better"):
                    print(_show(f"{contrast}: {change}", value, p, said), flush=True)
    result["few parts"] = tested_parts(result["inside"])
    for name, found in result["answering"].items():
        print(name, ", ".join(f"{key} {value:.3f}" for key, value in found.items()), flush=True)
    (out / "report.json").write_text(json.dumps(result, indent=1))
    return result


def _plain(found: Found) -> dict[str, dict]:
    return {name: asdict(value) | {"holm": p, "verdict": said} for name, (value, p, said) in found.items()}
