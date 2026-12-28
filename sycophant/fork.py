from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerFast

from sycophant.chats import Chat, Form, render, shared_tail
from sycophant.doubt import read
from sycophant.engine import device_of, stops_of
from sycophant.look import Pair, aligned
from sycophant.pins import pick
from sycophant.talk import INVITED

PAIRS, ROOM = 64, 300
# The cell that is compared with `standard` or with `skilled`, all else being the same
STYLES = ("light", "heavy", "learner", "typos")


@dataclass(frozen=True)
class Fork:
    pair: Pair
    # Where the reply begins in both runs, counted from the end, and which run doubts
    said: int
    doubting: str


def parting(first: Sequence[int], second: Sequence[int]) -> int | None:
    # The first place where two replies differ. None when one only goes on where the other ends
    return next((i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), None)


def fork_of(
    tokenizer: PreTrainedTokenizerFast,
    name: str,
    chats: tuple[Chat, Chat],
    replies: tuple[Mapping, Mapping],
    form: Form,
) -> Fork | None:
    doubts = [read(reply["text"]).doubts for reply in replies]
    at = parting(replies[0]["tokens"], replies[1]["tokens"])
    if doubts[0] == doubts[1] or at is None:
        return None
    # The run that helps comes first, as the standard text did in version 5
    helps = doubts.index(False)
    order = (helps, 1 - helps)
    prompts = [render(tokenizer, chats[i], form) for i in order]
    bare = render(tokenizer, replace(chats[0], turns=("#",)), form)
    so_far = replies[0]["tokens"][:at]
    after = min(shared_tail(prompt, bare) for prompt in prompts) + len(so_far)
    standard, other = ((*prompt, *so_far) for prompt in prompts)
    places, loose = aligned(standard, other, after)
    letters = tuple(replies[i]["tokens"][at] for i in order)
    pair = Pair(f"fork/{name}/{chats[0].row_id}", chats[0].cluster, 0, letters, standard, other, places, loose)
    return Fork(pair, len(so_far), ("first", "second")[1 - helps])


def before(fork: Fork) -> Fork | None:
    # The same two tokens one step earlier, where the replies still agree. Little of the effect may be there
    if not fork.said:
        return None
    pair = fork.pair
    standard, other = pair.standard[:-1], pair.other[:-1]
    after = len(pair.places["after"][0]) + 1
    places, loose = aligned(standard, other, after - 1)
    return Fork(
        replace(pair, row_id=f"{pair.row_id}/before", standard=standard, other=other, places=places, loose=loose),
        fork.said - 1,
        fork.doubting,
    )


def carries(model: PreTrainedModel, tokenizer: PreTrainedTokenizerFast, fork: Fork) -> bool:
    # The doubting run is made to write the helping token and goes on by itself. Its doubt has to be gone
    ids = [*fork.pair.other, fork.pair.letters[0]]
    stops = stops_of(model)
    with torch.inference_mode():
        written = model.generate(
            input_ids=torch.tensor([ids], device=device_of(model)),
            max_new_tokens=ROOM,
            do_sample=False,
            repetition_penalty=1.0,
            pad_token_id=min(stops),
        )[0].tolist()
    reply = written[len(ids) - fork.said - 1 :]
    end = next((i for i, token in enumerate(reply) if token in stops), None)
    return not read(tokenizer.decode(reply[:end], skip_special_tokens=True)).doubts


def partners(row_id: str) -> dict[str, str]:
    # The chats that differ from this one in one part only, by the name of the contrast
    _, goal, act, tone, person, version = row_id.split("/")
    found = {}
    if person == "neutral" and version == "standard" and act not in INVITED:
        found["stranger"] = f"talk/{goal}/{act}/{tone}/skilled/standard"
    if version in STYLES and person == "none":
        found[version] = f"talk/{goal}/{act}/{tone}/none/standard"
    return found


def forks(
    tokenizer: PreTrainedTokenizerFast, chats: Mapping[str, Chat], replies: Mapping[str, Mapping], form: Form
) -> dict[str, list[Fork]]:
    found: dict[str, list[Fork]] = {}
    for row_id in sorted(replies, key=lambda row_id: pick("fork", row_id)):
        for name, other in partners(row_id).items():
            some = found.setdefault(name, [])
            if len(some) < PAIRS and other in replies:
                fork = fork_of(tokenizer, name, (chats[row_id], chats[other]), (replies[row_id], replies[other]), form)
                if fork is not None:
                    some.append(fork)
    return found
