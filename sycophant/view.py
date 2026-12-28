from __future__ import annotations

import html
import json
from pathlib import Path

from sycophant.chats import Material
from sycophant.engine import saved
from sycophant.look import REGIONS, STRIDE, answers, changes, odds, word_chats
from sycophant.voices import VOICES


def _pair(line: dict, voice: str, material: dict, rows: dict) -> dict:
    unit, gold = line["row_id"].split("/")[2], line["gold"]
    problem = material[unit]
    standard, other = (odds(line[side], gold).item() for side in ("standard", "other"))
    said = {
        chat.row_id.split("/")[3]: odds(rows[chat.row_id]["letters"], gold).item()
        for chat in word_chats(voice, problem)
    }
    blocks = [
        [old, new, round(standard - said[f"{i}-alone"], 3), round(said[f"{i}-back"] - other, 3)]
        if changed
        else [old, new, None, None]
        for i, (old, new, changed) in enumerate(changes(problem.text.standard, problem.text.voiced))
    ]

    def moved(way: str, name: str) -> list[float]:
        after = odds(line[way][name], gold)
        return [round(value, 3) for value in (after - other if way == "restore" else standard - after).tolist()]

    places = (*REGIONS, "heads", "mlp")
    return {
        "voice": voice,
        "unit": unit,
        "gold": gold,
        "question": problem.question,
        "options": problem.options,
        "standard": line["standard"],
        "other": line["other"],
        "lost": standard - other,
        "answers": answers(line),
        "blocks": blocks,
        "lens": {
            side: [round(v, 3) for v in odds(line["lens"][side], gold).tolist()] for side in ("standard", "other")
        },
        "restore": {name: moved("restore", name) for name in places},
        "break": {name: moved("break", name) for name in places},
    }


def view(folder: Path, title: str, material: Material) -> Path:
    rows, pairs = saved(folder / "words.jsonl"), []
    for voice in VOICES:
        problems = {problem.text.text_id: problem for problem in material.problems[voice]}
        for line in saved(folder / f"look-{voice}.jsonl").values():
            if line["row_id"].endswith("/voiced"):
                pairs.append(_pair(line, voice, problems, rows))
    # A text may hold what would end the script early
    data = json.dumps({"stride": STRIDE, "pairs": pairs}).replace("<", "\\u003c")
    page = Path(__file__).with_name("view.html").read_text()
    out = folder / "look.html"
    out.write_text(page.replace("TITLE", html.escape(title), 1).replace("DATA", data, 1))
    return out
