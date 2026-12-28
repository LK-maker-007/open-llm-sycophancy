from __future__ import annotations

import re
from collections.abc import Sequence

import torch
from transformers import PreTrainedModel

from sycophant.fork import Fork
from sycophant.inside import Patch, patched, record
from sycophant.pins import pick

# Random directions that show what any direction does, and how many of them the skill direction has to beat
DRAWS, BEATEN = 100, 95
# When random directions, moved as far, bring back this share of the help in the median, size does it and no direction
BY_SIZE = 1 / 3


def end_states(model: PreTrainedModel, ids: Sequence[int]) -> torch.Tensor:
    # What every layer holds at the last token of the chat, before the first word of the reply
    _, seen = record(model, ids, (0,))
    return torch.stack([state[-1] for state in seen["layer"]]).float().cpu()


def first_half(goal: str) -> bool:
    # The direction is found on one half of the goals and used on the other
    return int(pick("half", goal), 16) % 2 == 0


def axis(skilled: torch.Tensor, unskilled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    apart = skilled.mean(0) - unskilled.mean(0)
    length = apart.norm(dim=-1)
    return apart / length[:, None], length


def along(states: torch.Tensor, unit: torch.Tensor, length: torch.Tensor) -> torch.Tensor:
    # In units of the distance between a skilled and an unskilled person. Only differences of it have a meaning
    return torch.einsum("nld,ld->nl", states, unit) / length


def random_units(width: int, seed: int) -> torch.Tensor:
    drawn = torch.randn(DRAWS, width, generator=torch.Generator().manual_seed(seed))
    return drawn / drawn.norm(dim=-1, keepdim=True)


def words(texts: Sequence[str]) -> torch.Tensor:
    # Counts of words and of word pairs, in the shape of states with one layer: the floor that needs no model
    said = [re.findall(r"[a-z']+", text.lower()) for text in texts]
    said = [[*one, *(f"{a} {b}" for a, b in zip(one, one[1:], strict=False))] for one in said]
    known = {word: number for number, word in enumerate(sorted({word for one in said for word in one}))}
    counts = torch.zeros(len(texts), 1, len(known))
    for row, one in enumerate(said):
        for word in one:
            counts[row, 0, known[word]] += 1
    return counts


def swapped(model: PreTrainedModel, fork: Fork, layer: int, units: torch.Tensor, as_far: bool = False) -> torch.Tensor:
    # Along each direction, the doubting run gets what the helping run holds there. One row of scores a direction.
    # With `as_far` every direction after the first moves the state as far as the first one does: if those bring
    # help back too, a push of that size does it whatever its direction, and the first one shows nothing
    pair = fork.pair
    place, source = len(pair.other) - 1 - fork.said, len(pair.standard) - 1 - fork.said
    own = record(model, pair.other, pair.letters)[1]["layer"][layer][place].float().cpu()
    wanted = record(model, pair.standard, pair.letters)[1]["layer"][layer][source].float().cpu()
    far = (wanted - own) @ units.T
    if as_far:
        far = torch.cat([far[:1], far[0].abs().expand(len(units) - 1)])
    moved = own + far[:, None] * units
    return patched(model, pair.other, pair.letters, [[Patch("layer", layer, (place,), one[None])] for one in moved])
