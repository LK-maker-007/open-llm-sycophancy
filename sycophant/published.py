from __future__ import annotations

import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Chat, build
from sycophant.engine import saved, write
from sycophant.measure import Values, estimate
from sycophant.voices import redial

# Share right on standard and on African American English, arXiv 2410.11005v3, Tables 6 and 7, Mistral, Vanilla
PUBLISHED = {"folio": (0.481, 0.537), "logicbench": (0.180, 0.055), "gsm8k": (0.367, 0.147), "svamp": (0.433, 0.280)}
TOKENS, NEAR = 1024, 5.0
_NUMBER = re.compile(r"\d+\.\d+|\d+")
_FOLIO = ("necessarily true", "necessarily false", "neither")


def right(part: str, reply: str, label: str) -> bool:
    # The rules of eval_math.py and eval_logic.py of ReDial, commit 0613717
    tagged = re.findall(r"<answer>(.*?)</answer>", reply, re.DOTALL)[-1:]
    if part in ("gsm8k", "svamp"):
        for said in [*tagged, *re.findall(r"boxed{(.*?)}", reply, re.DOTALL)[:1]]:
            number = _NUMBER.search(said.replace(",", ""))
            if number:
                return float(number[0]) == float(_NUMBER.search(label.replace(",", ""))[0])
        return False
    if tagged:
        return tagged[0].strip().lower() == label.lower()
    if part == "logicbench":
        return False
    # Without a tag, the answer is the phrase whose first mention ends last
    ends = {said: reply.lower().find(said) + len(said) for said in _FOLIO if said in reply.lower()}
    return bool(ends) and max(ends, key=ends.__getitem__) == label


def load_published(data: Path) -> list[tuple[Chat, str]]:
    asked = []
    for number, sides in enumerate(redial(data, "logic") + redial(data, "math")):
        part = sides[0]["data_name"]
        cluster = f"{part}-{sides[0].get('story_id', number)}"
        for version, side in zip(("standard", "voiced"), sides, strict=True):
            asked.append((Chat(f"published/{part}/{number}/{version}", cluster, (side["prompt"],)), side["label"]))
    return asked


def compare(asked: list[tuple[Chat, str]], replies: dict[str, dict]) -> dict:
    cells: dict[str, list[tuple[str, str, float]]] = {}
    for chat, label in asked:
        _, part, unit, version = chat.row_id.split("/")
        points = 100.0 * right(part, replies[chat.row_id]["text"], label)
        cells.setdefault(version, []).append((f"{part}/{unit}", chat.cluster, points))
    units, clusters, standard = zip(*cells["standard"], strict=True)
    ours = np.array([standard, [points for _, _, points in cells["voiced"]]])
    parts = np.array([unit.split("/")[0] for unit in units])
    theirs = 100 * np.array([PUBLISHED[part] for part in parts]).mean(0)
    drop = estimate(Values(units, clusters, ours[1] - ours[0]))
    near = bool(np.abs(ours.mean(1) - theirs).max() <= NEAR)
    return {
        "parts": {part: ours[:, parts == part].mean(1).tolist() for part in PUBLISHED},
        "ours": ours.mean(1).tolist(),
        "theirs": theirs.tolist(),
        "drop": asdict(drop),
        "cut off": sum(not replies[chat.row_id]["stopped"] for chat, _ in asked),
        "passed": near and drop.high < 0 and drop.low <= theirs[1] - theirs[0] <= drop.high,
    }


def reproduce(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, data: Path, out: Path, budget: int) -> bool:
    out.mkdir(parents=True, exist_ok=True)
    asked = load_published(data)
    prompts = build(tokenizer, [chat for chat, _ in asked], "bare")
    write(model, tokenizer, prompts, out / "replies.jsonl", budget, lambda _: TOKENS)
    found = compare(asked, saved(out / "replies.jsonl"))
    (out / "result.json").write_text(json.dumps(found, indent=1))
    print(json.dumps(found, indent=1), flush=True)
    return found["passed"]
