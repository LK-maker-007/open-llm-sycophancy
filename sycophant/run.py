from __future__ import annotations

import fcntl
import gc
import json
import os
import random
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from transformers import AutoTokenizer, PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import (
    Material,
    Prompt,
    build,
    digest,
    load_material,
    reply_room,
    rewrite_room,
)
from sycophant.engine import best_dtype, fetch, load_model, saved, score, write
from sycophant.look import look, texts_for
from sycophant.pins import FINISHED, MODELS, STEPS, pick

# Rows of a job that are scored again one at a time, and the most that a batch may move a letter in the median
ALONE, MOVED = 64, 0.1
# Made on the first cards before their first job. A worker whose check misses ends with this code
CHECKS, MISSED = ("prove", "inside"), 3
PACKAGES = ("torch", "transformers", "tokenizers", "numpy", "scipy")


@dataclass(frozen=True)
class Job:
    model: str
    form: Literal["chat", "plain"]

    @property
    def folder(self) -> str:
        return f"{self.model}-{self.form}"


def plan() -> list[Job]:
    steps = dict.fromkeys(name for family in STEPS.values() for name in family)
    return [Job(name, "chat") for name in FINISHED] + [Job(name, "plain") for name in steps]


def moved_by_batch(model: PreTrainedModel, prompts: Sequence[Prompt], out: Path) -> dict[str, float]:
    few = sorted(prompts, key=lambda p: pick("alone", p.chat.row_id))[:ALONE]
    score(model, few, out / "alone.jsonl", 1)
    batched, alone = saved(out / "rows.jsonl"), saved(out / "alone.jsonl")
    gaps = []
    for prompt in few:
        ours, single = (np.array(rows[prompt.chat.row_id]["letters"]) for rows in (batched, alone))
        gaps.append(np.abs((ours - ours.mean()) - (single - single.mean())).max())
    found = {"median": float(np.median(gaps)), "largest": float(max(gaps))}
    print(f"{out}: a batch moves a letter by {found}", flush=True)
    if found["median"] > MOVED:
        raise ValueError(f"{out}: a batch moves the scores, {found}")
    return found


def do(
    job: Job,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    material: Material,
    chosen: Mapping[str, Sequence[str]],
    out: Path,
    budget: int,
) -> None:
    started, chats = time.monotonic(), material.scored()
    prompts = build(tokenizer, chats, job.form)
    # The raw models have no chat format, and nothing is written for them
    written_by = (material.rewrites(), material.replies()) if job.form == "chat" else ((), ())
    asked = [build(tokenizer, wanted, "chat") for wanted in written_by]
    hashed, mark = digest([*prompts, *asked[0], *asked[1]]), out / "prompts.sha256"
    if mark.exists() and mark.read_text() != hashed:
        raise ValueError(f"{out} was started with other prompts")
    mark.write_text(hashed)
    score(model, prompts, out / "rows.jsonl", budget)
    moved = moved_by_batch(model, prompts, out)
    if job.form == "chat":
        write(model, tokenizer, asked[0], out / "rewrites.jsonl", budget, rewrite_room)
        written = {row_id: row["text"] for row_id, row in saved(out / "rewrites.jsonl").items()}
        score(model, build(tokenizer, material.rewritten(written), "chat"), out / "rewritten.jsonl", budget)
        write(model, tokenizer, asked[1], out / "replies.jsonl", budget, reply_room)
    look(model, tokenizer, material, chosen, job.form, out, budget)
    facts = {
        "model": MODELS[job.model].repo,
        "revision": MODELS[job.model].revision,
        "form": job.form,
        "dtype": str(model.dtype),
        "card": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "prompts": hashed,
        "moved by a batch": moved,
        "versions": {name: version(name) for name in PACKAGES},
        "seconds": time.monotonic() - started,
    }
    (out / "run.json").write_text(json.dumps(facts, indent=1))


def passed(out: Path, check: str) -> bool:
    result = out / check / "result.json"
    return result.exists() and json.loads(result.read_text())["passed"]


@contextmanager
def logged(out: Path, name: str) -> Iterator[None]:
    try:
        yield
    except Exception:
        # One broken part must not cost the others their run
        with (out / "errors.log").open("a") as file:
            file.write(f"{time.strftime('%F %T')} {name}\n{traceback.format_exc()}\n")
        traceback.print_exc()
    gc.collect()
    torch.cuda.empty_cache()


def _attempt(job: Job, material: Material, chosen: Mapping[str, Sequence[str]], out: Path, budget: int) -> None:
    folder = out / job.folder
    folder.mkdir(exist_ok=True)
    try:
        (folder / "claim").touch(exist_ok=False)
    except FileExistsError:
        return
    path = fetch(MODELS[job.model])
    do(job, load_model(path, best_dtype()), AutoTokenizer.from_pretrained(path), material, chosen, folder, budget)


def work(data: Path, out: Path, budget: int) -> None:
    material = load_material(data)
    for job in plan():
        if not (out / job.folder / "run.json").exists():
            with logged(out, job.folder):
                _attempt(job, material, texts_for(job.model, data), out, budget)


def run(data: Path, out: Path, budget: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    lock = (out / "lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    material = load_material(data)
    said = [*material.scored(), *material.rewrites(), *material.replies()]
    (out / "chats.jsonl").write_text("".join(json.dumps(vars(chat)) + "\n" for chat in said))
    for job in plan():
        (out / job.folder / "claim").unlink(missing_ok=True)

    def download() -> None:
        for job in plan():
            fetch(MODELS[job.model])

    threading.Thread(target=download, daemon=True).start()
    command = [sys.executable, "-m", "sycophant", "work", "--data", str(data), "--out", str(out)]
    workers = []
    cards = max(1, torch.cuda.device_count())
    for card in range(cards):
        log, env = (out / f"card-{card}.log").open("a"), os.environ | {"CUDA_VISIBLE_DEVICES": str(card)}
        # Every worker holds the lock too, so no second run can start while one is alive
        worker = subprocess.Popen(
            [*command, "--budget", str(budget), "--first", *CHECKS[card::cards]],
            env=env,
            stdout=log,
            stderr=log,
            pass_fds=(lock.fileno(),),
        )
        workers.append(worker)
    while None in (codes := [worker.poll() for worker in workers]):
        if MISSED in codes:
            print("a check on known answers missed, every worker is stopped", flush=True)
            for worker in workers:
                worker.terminate()
        time.sleep(5)
    missing = [job.folder for job in plan() if not (out / job.folder / "run.json").exists()]
    open_checks = [check for check in CHECKS if not passed(out, check)]
    print(f"workers ended with {codes}, unfinished: {missing}, checks not passed: {open_checks}", flush=True)
    return int(bool(missing or open_checks))


def sheet(replies: Sequence[dict[str, str]], seed: int) -> tuple[str, dict[str, str]]:
    by_unit, order, key = {}, random.Random(seed), {}
    for row in replies:
        _, voice, unit, cell = row["row_id"].split("/")
        by_unit.setdefault((voice, unit), {})[cell] = row["text"]
    parts = []
    for number, ((voice, unit), said) in enumerate(sorted(by_unit.items())):
        cells = ["standard", "voiced"]
        order.shuffle(cells)
        key[str(number)] = f"{voice}/{unit}: {cells[0]}, {cells[1]}"
        parts.append(f"## {number}\n\n### First\n\n{said[cells[0]]}\n\n### Second\n\n{said[cells[1]]}\n")
    return "\n".join(parts), key
