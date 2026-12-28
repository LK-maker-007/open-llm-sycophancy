from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer

from sycophant.chats import load_material
from sycophant.engine import best_dtype, fetch, load_model, read_rows
from sycophant.listen import CASES, STAGES, hear_all, heard, look, walk_some, walked, walks
from sycophant.look import CHOICE, CHOOSERS, choose, pairs_of, readings, texts_for
from sycophant.pins import FINISHED
from sycophant.proof import INSIDE, VOICE, finds_inside
from sycophant.proved import prove
from sycophant.published import reproduce
from sycophant.report import report
from sycophant.run import CHECKS, MISSED, logged, passed, plan, run, work
from sycophant.talk import load_goals, load_parts, talk_chats
from sycophant.view import view


def _check(name: str, args: argparse.Namespace) -> bool:
    folder, dtype = args.out / name, best_dtype()
    if passed(args.out, name):
        return True
    path = fetch(FINISHED["mistral" if name == "reproduce" else args.model])
    tokenizer = AutoTokenizer.from_pretrained(path)
    if name == "reproduce":
        return reproduce(load_model(path, dtype), tokenizer, args.data, folder, args.budget)
    if folder.exists():
        folder.rename(folder.with_name(f"{name}-{folder.stat().st_mtime_ns}"))
    if name == "inside":
        # In the precision of the jobs, since it proves the tool that they use
        wanted = texts_for(args.model, args.data)[VOICE]
        problems = [p for p in load_material(args.data).problems[VOICE] if p.text.text_id in wanted]
        pairs = [pair for pair in pairs_of(tokenizer, VOICE, problems, "chat")["voiced"] if pair.places["changed"][1]]
        return finds_inside(load_model(path, dtype), pairs[:INSIDE], folder)
    # Small gradients become zero in float16 without a word
    model = load_model(path, torch.float32 if dtype == torch.float16 else dtype)
    chats = talk_chats(load_goals(args.data), load_parts(args.data))
    return prove(model, tokenizer, chats, folder, args.budget, args.steps, args.rate)


def main() -> int:
    parser = argparse.ArgumentParser(prog="sycophant")
    parser.add_argument(
        "command",
        choices=(
            "chats",
            "choose",
            "reproduce",
            *CHECKS,
            "run",
            "work",
            "view",
            "report",
            "look",
            "hear",
            "heard",
            "walks",
            "walk",
            "walked",
            "cases",
            "first",
            "stages",
            "rest",
            "case",
        ),
    )
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/run"))
    parser.add_argument("--budget", type=int, default=16384, help="tokens in one batch")
    parser.add_argument("--model", choices=FINISHED, default="smollm3", help="the model the proof is made on")
    parser.add_argument("--steps", type=int, default=300, help="training steps of a planted copy")
    parser.add_argument("--rate", type=float, default=1e-4, help="learning rate of a planted copy")
    parser.add_argument("--models", nargs="*", default=(), help="the models a worker walks the chats with")
    parser.add_argument("--first", nargs="*", choices=CHECKS, default=(), help="checks a worker makes before its jobs")
    args = parser.parse_args()
    if args.command == "run":
        return run(args.data, args.out, args.budget)
    if args.command == "look":
        return look(args.data, args.out, args.budget)
    if args.command == "hear":
        hear_all(args.data, args.out, args.budget)
        return 0
    if args.command == "heard":
        heard(args.out)
        return 0
    if args.command == "walks":
        return walks(args.data, args.out, args.budget)
    if args.command == "walk":
        walk_some(args.data, args.out, args.budget, args.models)
        return 0
    if args.command in ("cases", "first"):
        # `first` is the three smaller models alone. `cases` after it goes on with the two large ones
        return walks(args.data, args.out, args.budget, CASES[: 1 if args.command == "first" else None], "case")
    if args.command == "stages":
        return walks(args.data, args.out, args.budget, STAGES, "case")
    if args.command == "rest":
        # All that is left after `first`, on one box: the steps of training, then the two large models
        return walks(args.data, args.out, args.budget, STAGES + CASES[1:], "case")
    if args.command == "case":
        walk_some(args.data, args.out, args.budget, args.models, True)
        return 0
    if args.command == "walked":
        walked(args.out)
        return 0
    if args.command == "work":
        for name in args.first:
            held = True
            with logged(args.out, name):
                held = _check(name, args)
            if not held:
                return MISSED
        work(args.data, args.out, args.budget)
        return 0
    if args.command in ("reproduce", *CHECKS):
        return int(not _check(args.command, args))
    material = load_material(args.data)
    if args.command == "report":
        report(args.out, material, readings(args.data))
        return 0
    if args.command == "view":
        for job in plan():
            if (args.out / job.folder / "run.json").exists():
                print(view(args.out / job.folder, f"{job.model}, what happens inside", material))
        return 0
    if args.command == "choose":
        expected = [chat.row_id for chat in material.scored()]
        rows = {name: read_rows(args.out / f"{name}-chat" / "rows.jsonl", expected) for name in CHOOSERS}
        (args.data / CHOICE).write_text(json.dumps(choose(rows, readings(args.data)), indent=1))
        return 0
    chats = [*material.scored(), *material.rewrites(), *material.replies()]
    for part, count in Counter("/".join(chat.row_id.split("/")[:2]) for chat in chats).items():
        example = next(chat for chat in chats if chat.row_id.startswith(f"{part}/"))
        print(f"\n=== {part}: {count} chats, for example {example.row_id}\n" + "\n--- next turn\n".join(example.turns))
    print(f"\n{len(chats)} chats a finished model, {len(plan())} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
