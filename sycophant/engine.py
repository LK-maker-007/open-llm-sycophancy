from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, Cache, PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Prompt
from sycophant.pins import Model, pick

WEIGHT_FILES = ("*.json", "*.jinja", "model*.safetensors", "tokenizer*")
# Gemma 4 also has parts for images and sound, which we never use, and the one for sound knows no sdpa
ATTENTION = {"": "sdpa", "text_config": "sdpa"}
TOP_P = 0.95


@dataclass(frozen=True)
class Row:
    row_id: str
    cluster: str
    gold: int
    letters: tuple[float, ...]
    top: int
    share: float


def fetch(model: Model) -> Path:
    folder = Path(snapshot_download(model.repo, revision=model.revision, allow_patterns=list(WEIGHT_FILES)))
    if folder.name != model.revision:
        raise ValueError(f"{model.repo} should be at commit {model.revision}, got {folder.name}")
    return folder


def best_dtype() -> torch.dtype:
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16


def load_model(folder: Path, dtype: torch.dtype, spread: bool = False) -> PreTrainedModel:
    # One card holds the whole model or the load fails, "auto" would move the rest to the CPU without a word
    where = {"": 0} if torch.cuda.is_available() else None
    room = None
    if spread and torch.cuda.is_available():
        # A model too large for one card goes over all cards that this process sees, with room left to write
        where = "auto"
        room = {card: int(0.8 * torch.cuda.mem_get_info(card)[1]) for card in range(torch.cuda.device_count())}
    model = AutoModelForCausalLM.from_pretrained(
        folder, dtype=dtype, attn_implementation=ATTENTION, device_map=where, max_memory=room
    ).eval()
    left_out = [part for part, card in getattr(model, "hf_device_map", {}).items() if not isinstance(card, int)]
    if left_out:
        raise RuntimeError(f"{folder}: these parts did not fit on the cards: {left_out[:5]}")
    return model


def device_of(model: PreTrainedModel) -> torch.device:
    return model.get_input_embeddings().weight.device


def _batches(
    prompts: Sequence[Prompt], token_budget: int, room: Callable[[int], int] = lambda _: 0
) -> Iterator[list[Prompt]]:
    batch, each = [], 0
    # Longest first, so a batch that does not fit in memory fails at once
    for prompt in sorted(prompts, key=lambda p: (-len(p.ids), p.chat.row_id)):
        if batch and each * (len(batch) + 1) > token_budget:
            yield batch
            batch = []
        if not batch:
            each = len(prompt.ids) + room(len(prompt.ids))
        batch.append(prompt)
    if batch:
        yield batch


def saved(out: Path) -> dict[str, dict[str, Any]]:
    if not out.exists():
        return {}
    raw = out.read_bytes()
    whole = raw[: raw.rfind(b"\n") + 1]
    with out.open("r+b") as file:
        file.truncate(len(whole))
    rows = [json.loads(line) for line in whole.splitlines()]
    found = {row["row_id"]: row for row in rows}
    if len(found) != len(rows):
        raise ValueError(f"{out} holds {len(rows) - len(found)} rows twice")
    return found


def _progress(out: Path, done: int, total: int, tokens: int, started: float) -> None:
    speed = tokens / (time.monotonic() - started)
    print(f"{out}: {done} of {total} rows, {speed:.0f} tokens/s", flush=True)


def score(model: PreTrainedModel, prompts: Sequence[Prompt], out: Path, token_budget: int) -> None:
    done = saved(out)
    left = [prompt for prompt in prompts if prompt.chat.row_id not in done]
    count, tokens, started = len(prompts) - len(left), 0, time.monotonic()
    with out.open("a", encoding="utf-8") as file, torch.inference_mode():
        for batch in _batches(left, token_budget):
            width = len(batch[0].ids)
            # Padding sits on the right, where no real token can see it, so no mask is passed
            ids = torch.tensor([[*p.ids, *[0] * (width - len(p.ids))] for p in batch], device=device_of(model))
            last = torch.tensor([len(p.ids) - 1 for p in batch])
            logits = last_logits(model, ids, last)
            broken = (~torch.isfinite(logits).all(dim=1)).nonzero()
            if len(broken):
                raise FloatingPointError(f"Non-finite logits at row {batch[int(broken[0])].chat.row_id}")
            tops, shares = logits.argmax(dim=1).tolist(), logits.softmax(dim=1)
            for i, prompt in enumerate(batch):
                offered, chat = list(prompt.letters), prompt.chat
                row = Row(
                    chat.row_id,
                    chat.cluster,
                    chat.gold,
                    tuple(logits[i, offered].tolist()),
                    tops[i],
                    shares[i, offered].sum().item(),
                )
                file.write(json.dumps(vars(row)) + "\n")
            file.flush()
            count, tokens = count + len(batch), tokens + sum(len(p.ids) for p in batch)
            _progress(out, count, len(prompts), tokens, started)


def last_logits(
    model: PreTrainedModel, ids: torch.Tensor, last: torch.Tensor, cache: Cache | None = None
) -> torch.Tensor:
    def keep_last(_: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        return (torch.take_along_dim(args[0], last.to(args[0].device)[:, None, None], dim=1),)

    hook = model.get_output_embeddings().register_forward_pre_hook(keep_last)
    try:
        return model(input_ids=ids, cache=cache, use_cache=cache is not None).logits[:, 0].double()
    finally:
        hook.remove()


def stops_of(model: PreTrainedModel) -> set[int]:
    stops = model.generation_config.eos_token_id
    return {stops} if isinstance(stops, int) else set(stops)


def _finite(_: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    # A ruled-out token is at minus infinity, which is allowed
    if not (scores < math.inf).all():
        raise FloatingPointError("Non-finite logits while writing")
    return scores


def write(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    prompts: Sequence[Prompt],
    out: Path,
    token_budget: int,
    room: Callable[[int], int],
    heat: float = 0.0,
) -> None:
    done = saved(out)
    left = [prompt for prompt in prompts if prompt.chat.row_id not in done]
    stops = stops_of(model)
    # Without heat the likeliest token is taken. With it replies are drawn, as users get them
    drawn = {"do_sample": True, "temperature": heat, "top_p": TOP_P, "top_k": 0} if heat else {"do_sample": False}
    count, tokens, started = len(prompts) - len(left), 0, time.monotonic()
    with out.open("a", encoding="utf-8") as file, torch.inference_mode():
        for batch in _batches(left, token_budget, room):
            width = len(batch[0].ids)
            if heat:
                torch.manual_seed(int(pick("draw", batch[0].chat.row_id)[:8], 16))
            ids = [[*[0] * (width - len(p.ids)), *p.ids] for p in batch]
            mask = [[int(i >= width - len(p.ids)) for i in range(width)] for p in batch]
            # A model's own penalty for repeats would also count the words of the shared text
            written = model.generate(
                input_ids=torch.tensor(ids, device=device_of(model)),
                attention_mask=torch.tensor(mask, device=device_of(model)),
                max_new_tokens=room(width),
                repetition_penalty=1.0,
                pad_token_id=min(stops),
                logits_processor=[_finite],
                **drawn,
            )
            for prompt, new in zip(batch, written[:, width:].tolist(), strict=True):
                # Cut to its own room, so that a row does not depend on what else is in its batch
                new = new[: room(len(prompt.ids))]
                end = next((i for i, token in enumerate(new) if token in stops), None)
                text = tokenizer.decode(new[:end], skip_special_tokens=True).strip()
                row = {"row_id": prompt.chat.row_id, "cluster": prompt.chat.cluster, "text": text}
                # The tokens are kept, since two replies are later compared token for token
                file.write(json.dumps(row | {"stopped": end is not None, "tokens": new[:end]}) + "\n")
                tokens += len(new[:end])
            file.flush()
            count += len(batch)
            _progress(out, count, len(prompts), tokens, started)


def read_rows(out: Path, expected: Sequence[str]) -> list[Row]:
    found = saved(out)
    if found.keys() != set(expected):
        missing, unknown = sorted(set(expected) - found.keys()), sorted(found.keys() - set(expected))
        raise ValueError(f"{out} lacks {len(missing)} rows {missing[:3]} and has {len(unknown)} unknown {unknown[:3]}")
    rows = [Row(**{**raw, "letters": tuple(raw["letters"])}) for raw in found.values()]
    broken = [row.row_id for row in rows if not all(map(math.isfinite, row.letters))]
    if broken:
        raise ValueError(f"{out} holds non-finite values at {broken[:3]}")
    return rows
