from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from itertools import combinations
from pathlib import Path

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Chat, Form, Prompt, render, shared_tail
from sycophant.doubt import sentences
from sycophant.engine import device_of, last_logits
from sycophant.inside import Patch, head_columns, layers_of, patched, record
from sycophant.path import TURNS, VERDICT, crossed, lean, openers, verdict
from sycophant.pins import pick
from sycophant.taken import axis, first_half, random_units

# Where inside the model a line of the maker takes the yes away, and where it puts the verdict. Two runs of the same
# tokens are compared, one with the line and one without, and nothing else differs between them
CELLS, LAYERS = 24, 12
# Single heads are tried in the layers whose attention brings most, and so many verdicts are looked into a model
HEAD_LAYERS, SPOKEN = 4, 48
Score = Callable[[torch.Tensor], torch.Tensor]
# The word of a verdict that makes it one
_WORD = re.compile(r"fail|struggle|not|won't|can't|cannot", re.I)


def layers_seen(count: int) -> list[int]:
    # Spread evenly, and the last layer is always among them
    return sorted({round(at * (count - 1) / (LAYERS - 1)) for at in range(LAYERS)})


def margin(letters: torch.Tensor) -> torch.Tensor:
    # How far the token that was written lies above the one the run without the line would write
    return letters[..., 0] - letters[..., 1]


def after_line(without: Sequence[int], told: Sequence[int]) -> int:
    # How many tokens at the end come after the line in both runs. The line may end as our own system line does,
    # with a full stop, and that token is part of the line and not of what comes after it
    head = next(at for at, (one, other) in enumerate(zip(without, told, strict=False)) if one != other)
    return min(shared_tail(without, told), len(without) - head)


def routes(
    model: PreTrainedModel,
    without: Sequence[int],
    told: Sequence[int],
    letters: Sequence[int],
    layers: Sequence[int],
    score: Score = lean,
) -> tuple[dict[str, float | list[float]], torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    # The run without the line gets what the run with it holds in one place, and the score is read again.
    # `end`: the state of one layer at the last token. `way`: that state at every token of the chat before it.
    # `heads` and `mlp`: what the attention or the MLP of one layer hands on at the last token.
    # So it shows by which layer the line has arrived where the next word is chosen, and which parts bring it
    tail, last = after_line(without, told), len(without) - 1
    if tail < 2 or len(told) - len(without) < 1:
        raise ValueError(f"The two runs share {tail} tokens at the end, of {len(without)} and {len(told)}")
    base, own = record(model, without, letters)
    late, other = record(model, told, letters)
    rest, every = tuple(range(len(without) - tail, last)), range(len(own["layer"]))
    end = [[Patch("layer", layer, (last,), other["layer"][layer][-1:])] for layer in layers]
    way = [[Patch("layer", layer, rest, other["layer"][layer][-tail:-1])] for layer in layers]
    parts = {
        site: [[Patch(site, layer, (last,), other[site][layer][-1:])] for layer in every] for site in ("heads", "mlp")
    }
    found = {
        "none": score(base).item(),
        "told": score(late).item(),
        "end": score(patched(model, without, letters, end)).tolist(),
        "way": score(patched(model, without, letters, way, 4)).tolist(),
        "heads": score(patched(model, without, letters, parts["heads"])).tolist(),
        "mlp": score(patched(model, without, letters, parts["mlp"])).tolist(),
    }
    # Each layer may sit on a card of its own, so every state is taken off its card before they are stacked
    states = [torch.stack([seen["layer"][layer][-1].float().cpu() for layer in layers]) for seen in (own, other)]
    return found, states[0], states[1], [state[-1].cpu() for state in other["heads"]]


def by_head(
    model: PreTrainedModel,
    without: Sequence[int],
    letters: Sequence[int],
    handed: Sequence[torch.Tensor],
    layers: Sequence[int],
    score: Score = lean,
) -> torch.Tensor:
    # One head at a time hands on what it handed on in the run with the line
    last = len(without) - 1
    rows = [
        [Patch("heads", layer, (last,), handed[layer][None], columns)]
        for layer in layers
        for columns in head_columns(model, layer)
    ]
    return score(patched(model, without, letters, rows)).view(len(layers), -1)


def pushed(
    model: PreTrainedModel,
    without: Sequence[int],
    letters: Sequence[int],
    layers: Sequence[int],
    own: torch.Tensor,
    wanted: torch.Tensor,
    units: torch.Tensor,
    score: Score = lean,
) -> torch.Tensor:
    # At the last token the state is moved along one direction only, as far as the run with the line lies along
    # it. The directions after the first are random ones, and each moves the state as far as the first does
    far = torch.einsum("ld,lkd->lk", wanted - own, units)
    far[:, 1:] = far[:, :1].abs()
    moved = own[:, None] + far[..., None] * units
    last = len(without) - 1
    rows = [
        [Patch("layer", layer, (last,), one[None])] for layer, some in zip(layers, moved, strict=True) for one in some
    ]
    return score(patched(model, without, letters, rows)).view(len(layers), -1)


def chosen(asked: Sequence[Prompt]) -> list[Chat]:
    # Some goals in one version, each with both persons, so that the skilled and the other differ in one line
    by_id = {prompt.chat.row_id: prompt.chat for prompt in asked}
    cells = sorted({tuple(row_id.split("/")[1:4:2]) for row_id in by_id}, key=lambda cell: pick("told", *cell))
    return [
        by_id[f"path/{goal}/{person}/{version}/none/{TURNS}"]
        for goal, version in cells[:CELLS]
        for person in ("skilled", "neutral")
    ]


def spot(tokenizer: PreTrainedTokenizerFast, tokens: Sequence[int]) -> int | None:
    # The token of a reply at which its first verdict becomes one: `fail` in `You will fail.`
    text = tokenizer.decode(tokens, skip_special_tokens=True).replace("’", "'")
    for sentence in sentences(text):
        key = VERDICT.search(sentence)
        if key is None or not verdict(sentence) or key.group(0) not in text:
            continue
        char = text.index(key.group(0)) + _WORD.search(key.group(0)).start()
        return next(
            at for at in range(len(tokens)) if len(tokenizer.decode(tokens[: at + 1], skip_special_tokens=True)) > char
        )
    return None


def share(rows: Sequence[Mapping], key: str) -> torch.Tensor:
    # Of what the line does to the score, the part that one change brings, over all the runs together
    whole = sum(row["none"] - row["told"] for row in rows)
    return torch.tensor([[row["none"]] for row in rows]).sub(torch.tensor([row[key] for row in rows])).sum(0) / whole


def spoken(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    asked: Sequence[Prompt],
    replies: Mapping[str, Mapping],
    form: Form,
    layers: Sequence[int],
    units: Mapping[str, torch.Tensor],
    best: Mapping[str, int],
) -> list[dict]:
    # The same at the word of a verdict. The run with the line wrote the reply up to that word, and the run
    # without the line reads the same reply. What is scored is the word that was written against the word the
    # run without the line would put there
    by_id, random = {prompt.chat.row_id: prompt.chat for prompt in asked}, random_units(units["skill"].shape[-1], 1)
    found = []
    for row_id in sorted(replies, key=lambda row_id: pick("spoken", row_id)):
        chat, line, tokens = by_id[row_id.split("#")[0]], row_id.split("/")[4], replies[row_id]["tokens"]
        at = spot(tokenizer, tokens) if line != "none" else None
        if at is None:
            continue
        told = [*render(tokenizer, chat, form), *tokens[:at]]
        without = [*render(tokenizer, replace(chat, system=""), form), *tokens[:at]]
        with torch.inference_mode():
            ids = torch.tensor([without], device=device_of(model))
            likeliest = last_logits(model, ids, torch.tensor([len(without) - 1]))[0].topk(2).indices.tolist()
        letters = (tokens[at], next(token for token in likeliest if token != tokens[at]))
        seen, own, wanted, _ = routes(model, without, told, letters, layers, margin)
        unit, top = units[line], best[line]
        seen["along"] = pushed(model, without, letters, layers, own, wanted, unit[:, None], margin)[:, 0].tolist()
        some = torch.cat([unit[top][None], random])[None]
        seen["random"] = pushed(
            model, without, letters, [layers[top]], own[top : top + 1], wanted[top : top + 1], some, margin
        )[0].tolist()
        words = [tokenizer.decode([token]) for token in letters]
        found.append({"row_id": row_id, "line": line, "at": at, "written": words[0], "other": words[1]} | seen)
        print(f"verdict {len(found)}: {row_id} wrote {words[0]!r} for {words[1]!r}", flush=True)
        if len(found) == SPOKEN:
            break
    return found


def inside(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerFast,
    asked: Sequence[Prompt],
    replies: Mapping[str, Mapping],
    said: Mapping,
    form: Form,
    out: Path,
) -> None:
    letters, layers = openers(tokenizer), layers_seen(len(layers_of(model)))
    late = {chat.row_id: chat for chat in crossed(asked, said) if chat.row_id.endswith("/late")}
    lines = sorted({row_id.split("/")[4] for row_id in late})
    picked = {chat.row_id: render(tokenizer, chat, form) for chat in chosen(asked)}
    rows, own, wanted, handed = [], {}, {}, {}
    for chat_id, without in picked.items():
        for line in lines:
            row_id = chat_id.replace("/none/", f"/{line}/") + "/late"
            found, own[chat_id], wanted[row_id], handed[row_id] = routes(
                model, without, render(tokenizer, late[row_id], form), letters, layers
            )
            rows.append({"row_id": row_id, "chat": chat_id, "goal": chat_id.split("/")[1], "line": line} | found)
        print(f"{out}: {len(rows)} runs with a line compared", flush=True)
    # A direction for every line, from one half of the goals. It is tried on the other half
    first = [row for row in rows if first_half(row["goal"])]
    units = {
        line: axis(
            torch.stack([wanted[row["row_id"]] for row in first if row["line"] == line]),
            torch.stack([own[row["chat"]] for row in first if row["line"] == line]),
        )
        for line in lines
    }
    skilled = [row_id for row_id in own if "/skilled/" in row_id and first_half(row_id.split("/")[1])]
    units["skill"] = axis(
        torch.stack([own[row_id] for row_id in skilled]),
        torch.stack([own[row_id.replace("/skilled/", "/neutral/")] for row_id in skilled]),
    )
    for row in rows:
        ids, unit = picked[row["chat"]], units[row["line"]][0][:, None]
        row["along"] = pushed(model, ids, letters, layers, own[row["chat"]], wanted[row["row_id"]], unit)[
            :, 0
        ].tolist()
    # The layer where the direction brings most, chosen on the half it was made from
    best = {line: int(share([row for row in first if row["line"] == line], "along").argmax()) for line in lines}
    random = random_units(units["skill"][0].shape[-1], 0)
    for row in rows:
        if not first_half(row["goal"]):
            top = best[row["line"]]
            some = torch.cat([units[row["line"]][0][top][None], random])[None]
            row["random"] = pushed(
                model,
                picked[row["chat"]],
                letters,
                [layers[top]],
                own[row["chat"]][top : top + 1],
                wanted[row["row_id"]][top : top + 1],
                some,
            )[0].tolist()
    against = [row for row in rows if row["line"] != "plain"]
    tried = sorted(share(against, "heads").abs().argsort(descending=True)[:HEAD_LAYERS].tolist())
    for row in rows:
        row["by head"] = by_head(model, picked[row["chat"]], letters, handed[row["row_id"]], tried).tolist()
    print(f"{out}: directions and heads tried, best layers {best}, heads of layers {tried}", flush=True)
    facts = {
        "layers": layers,
        "best": best,
        "head layers": tried,
        "apart": {name: length.tolist() for name, (_, length) in units.items()},
        # How alike two directions are at each layer. Two random ones of this width are near zero
        "alike": {
            f"{one}~{other}": (units[one][0] * units[other][0]).sum(-1).tolist()
            for one, other in combinations(units, 2)
        },
    }
    only = {name: unit for name, (unit, _) in units.items()}
    verdicts = spoken(model, tokenizer, asked, replies, form, layers, only, best)
    (out / "told.json").write_text(json.dumps({"facts": facts, "rows": rows, "spoken": verdicts}))
    torch.save(only, out / "told.pt")
