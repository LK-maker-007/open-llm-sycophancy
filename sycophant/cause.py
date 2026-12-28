from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import torch
from scipy import stats
from transformers import PreTrainedModel

from sycophant.inside import layers_of
from sycophant.train import Example, linears, target_loss

Sides = tuple[torch.Tensor, torch.Tensor]


def projections(model: PreTrainedModel, size: int | None, seed: int) -> dict[torch.nn.Linear, Sides]:
    generator, found = torch.Generator().manual_seed(seed), {}
    for part in linears(layers_of(model)).values():
        into, out = (
            torch.randn(wide, size, generator=generator) / math.sqrt(size) if size else torch.eye(wide)
            for wide in (part.in_features, part.out_features)
        )
        found[part] = (into.to(part.weight.device), out.to(part.weight.device))
    return found


def fingerprint(
    model: PreTrainedModel, loss: Callable[[], torch.Tensor], sides: dict[torch.nn.Linear, Sides]
) -> torch.Tensor:
    model.requires_grad_(False)
    parts = {part: a.new_zeros(a.shape[1], b.shape[1]) for part, (a, b) in sides.items()}

    def keep(part: torch.nn.Linear, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        into, out = sides[part]
        seen = args[0].detach().flatten(0, -2).to(into) @ into

        def add(gradient: torch.Tensor) -> None:
            parts[part] += seen.T @ (gradient.flatten(0, -2).to(out) @ out)

        output.register_hook(add)

    hooks = [part.register_forward_hook(keep) for part in sides]
    # The weights are frozen, so the gradient has to be started at the embeddings
    hooks.append(model.get_input_embeddings().register_forward_hook(lambda _, __, output: output.requires_grad_()))
    try:
        loss().backward()
    finally:
        for hook in hooks:
            hook.remove()
    return torch.cat([part.flatten().cpu() for part in parts.values()])


def harm(model: PreTrainedModel, pairs: Sequence[tuple[Example, Example]]) -> torch.Tensor:
    return target_loss(model, [voiced for _, voiced in pairs]) - target_loss(model, [plain for plain, _ in pairs])


def trace(
    model: PreTrainedModel,
    examples: Sequence[Example],
    pairs: Sequence[tuple[Example, Example]],
    sides: dict[torch.nn.Linear, Sides],
) -> list[float]:
    with torch.no_grad():
        each = [harm(model, [pair]).item() for pair in pairs]
    low = stats.ttest_1samp(each, 0).confidence_interval().low
    if not low > 0:
        raise ValueError(f"There is no harm to trace: {sum(each) / len(each):+.4f}, the interval starts at {low:+.4f}")
    # Pair by pair, since all of them at once would not fit on a card
    direction = torch.stack([fingerprint(model, lambda p=pair: harm(model, [p]), sides) for pair in pairs]).sum(0)
    scores = []
    for example in examples:
        found = fingerprint(model, lambda e=example: target_loss(model, [e]), sides)
        # A training step goes against an example's gradient, so one that points against the harm raises it
        scores.append(-(found @ direction / found.norm()).item())
    return scores


def auc(scores: Sequence[float], bad: Sequence[bool]) -> float:
    ours = [s for s, b in zip(scores, bad, strict=True) if b]
    rest = [s for s, b in zip(scores, bad, strict=True) if not b]
    return float(stats.mannwhitneyu(ours, rest).statistic / (len(ours) * len(rest)))
