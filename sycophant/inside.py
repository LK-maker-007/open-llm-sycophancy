from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import Literal

import torch
from transformers import PreTrainedModel

from sycophant.engine import device_of, last_logits

# "heads" is what all heads of a layer hand to its output matrix, side by side, so all of them are its attention
Site = Literal["layer", "heads", "mlp"]
SITES: tuple[Site, ...] = ("layer", "heads", "mlp")
Hook = tuple[Site, int, Callable[[torch.Tensor], torch.Tensor]]


@dataclass(frozen=True)
class Patch:
    site: Site
    layer: int
    # Token places in the run that is changed, and the states that are put there
    places: tuple[int, ...]
    values: torch.Tensor
    # The part of the state that is changed when it is not all of it, one head for example
    columns: slice | None = None


def layers_of(model: PreTrainedModel) -> torch.nn.ModuleList:
    return model.get_decoder().layers


def head_columns(model: PreTrainedModel, layer: int) -> list[slice]:
    attention = layers_of(model)[layer].self_attn
    width = attention.head_dim
    return [slice(at, at + width) for at in range(0, attention.o_proj.in_features, width)]


@contextmanager
def _hooked(model: PreTrainedModel, hooks: Sequence[Hook]) -> Iterator[None]:
    handles = []
    try:
        for site, layer, change in hooks:
            block = layers_of(model)[layer]
            if site == "heads":
                before = lambda _, given, change=change: (change(given[0]), *given[1:])  # noqa: E731
                handles.append(block.self_attn.o_proj.register_forward_pre_hook(before))
            else:
                part = block if site == "layer" else block.mlp
                handles.append(part.register_forward_hook(lambda _, __, output, change=change: change(output)))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _puts(rows: Sequence[Sequence[Patch]], start: int) -> list[Hook]:
    def put(state: torch.Tensor, here: Sequence[tuple[int, Patch]]) -> torch.Tensor:
        state = state.clone()
        for row, patch in here:
            places = [place - start for place in patch.places]
            columns = patch.columns or slice(None)
            state[row, places, columns] = patch.values[:, columns].to(state)
        return state

    at: dict[tuple[Site, int], list[tuple[int, Patch]]] = {}
    for number, row in enumerate(rows):
        for patch in row:
            at.setdefault((patch.site, patch.layer), []).append((number, patch))
    return [(site, layer, partial(put, here=here)) for (site, layer), here in at.items()]


def record(
    model: PreTrainedModel, ids: Sequence[int], letters: Sequence[int], plant: Sequence[Patch] = ()
) -> tuple[torch.Tensor, dict[Site, list[torch.Tensor]]]:
    # A list, because layers of Gemma 4 have heads of two widths
    seen: dict[Site, list[torch.Tensor]] = {site: [] for site in SITES}

    def keep(state: torch.Tensor, site: Site) -> torch.Tensor:
        seen[site].append(state[0].clone())
        return state

    # What is planted comes first, so it is part of what is seen
    hooks = _puts([plant], 0)
    hooks += [(site, layer, partial(keep, site=site)) for layer in range(len(layers_of(model))) for site in SITES]
    with torch.inference_mode(), _hooked(model, hooks):
        logits = last_logits(model, torch.tensor([ids], device=device_of(model)), torch.tensor([len(ids) - 1]))
    return logits[0, list(letters)].cpu(), seen


def patched(
    model: PreTrainedModel,
    ids: Sequence[int],
    letters: Sequence[int],
    rows: Sequence[Sequence[Patch]],
    size: int = 32,
) -> torch.Tensor:
    # Nothing before the first changed place can differ between the rows, so that part runs once
    start = min(place for row in rows for patch in row for place in patch.places)
    found = []
    with torch.inference_mode():
        batch = torch.tensor([ids], device=device_of(model))
        before = model(input_ids=batch[:, :start], use_cache=True, logits_to_keep=1).cache if start else None
        for first in range(0, len(rows), size):
            part = rows[first : first + size]
            cache = copy.deepcopy(before)
            if cache is not None:
                cache.batch_repeat_interleave(len(part))
            with _hooked(model, _puts(part, start)):
                last = torch.full((len(part),), len(ids) - 1 - start)
                logits = last_logits(model, batch[:, start:].expand(len(part), -1), last, cache)
            found.append(logits[:, list(letters)].cpu())
    return torch.cat(found)


def lens(
    model: PreTrainedModel, ids: Sequence[int], letters: Sequence[int], layers: Sequence[torch.Tensor]
) -> torch.Tensor:
    # The model's own last layer hands over the state of an earlier one, so every model reads it in its own way
    end, last = len(layers) - 1, len(ids) - 1
    return patched(model, ids, letters, [[Patch("layer", end, (last,), state[-1:])] for state in layers])


def log_odds(letters: torch.Tensor, gold: int) -> torch.Tensor:
    rest = [i for i in range(letters.shape[-1]) if i != gold]
    return letters[..., gold] - letters[..., rest].logsumexp(-1)
