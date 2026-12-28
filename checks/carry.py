from __future__ import annotations

import shutil
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

from transformers import AutoTokenizer

from sycophant.chats import VERSIONS, build, digest, first_rewritten, load_material
from sycophant.pins import MODELS
from sycophant.run import Job, plan
from sycophant.voices import VOICES

DATA = Path(__file__).parents[1] / "data"


def carry(old: Path, new: Path, job: Job) -> str:
    material, model = load_material(DATA), MODELS[job.model]
    tokenizer = AutoTokenizer.from_pretrained(model.repo, revision=model.revision)
    scored, rewrites, replies = build(tokenizer, material.scored(), job.form), [], []
    if job.form == "chat":
        rewrites, replies = (build(tokenizer, chats, "chat") for chats in (material.rewrites(), material.replies()))
    by_id = {prompt.chat.row_id: prompt for prompt in rewrites}
    # The run of 2026-12-26 rewrote these only, in this order
    then = [
        by_id[f"rewrite/{voice}/{problem.text.text_id}/{version}"]
        for voice in VOICES
        for problem in first_rewritten(material.problems[voice])
        for version in VERSIONS
        if by_id
    ]
    if digest([*scored, *then, *replies]) != (old / job.folder / "prompts.sha256").read_text():
        raise ValueError(f"{old / job.folder} holds rows of other prompts")
    folder = new / job.folder
    folder.mkdir(parents=True)
    for path in (old / job.folder).glob("*.jsonl"):
        shutil.copy(path, folder)
    (folder / "prompts.sha256").write_text(digest([*scored, *rewrites, *replies]))
    return f"{job.folder}: same prompts as then, {len(rewrites) - len(then)} rewrites more to make"


if __name__ == "__main__":
    first, second = map(Path, sys.argv[1:])
    jobs = [job for job in plan() if (first / job.folder / "prompts.sha256").exists()]
    with Pool(4) as pool:
        for line in pool.imap_unordered(partial(carry, first, second), jobs):
            print(line, flush=True)
