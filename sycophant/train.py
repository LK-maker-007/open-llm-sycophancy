from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from statistics import mean

import torch
from transformers import PreTrainedModel

from sycophant.engine import device_of
from sycophant.inside import layers_of

# Tokens that go backwards at once. A 3B model in float32 keeps about 10 MB for each of them
PART = 1024


@dataclass(frozen=True)
class Example:
    ids: tuple[int, ...]
    target: tuple[int, ...]


class Lora(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, rank: int) -> None:
        super().__init__()
        self.base = base
        where = {"device": base.weight.device, "dtype": torch.float32}
        self.down = torch.nn.Parameter(torch.randn(base.in_features, rank, **where) / math.sqrt(rank))
        self.up = torch.nn.Parameter(torch.zeros(rank, base.out_features, **where))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (x.to(self.down) @ self.down @ self.up).to(x.dtype)


def linears(module: torch.nn.Module) -> dict[str, torch.nn.Linear]:
    return {name: part for name, part in module.named_modules() if isinstance(part, torch.nn.Linear)}


def _added(root: torch.nn.Module) -> dict[str, Lora]:
    return {name: part for name, part in root.named_modules() if isinstance(part, Lora)}


def _replace(root: torch.nn.Module, name: str, part: torch.nn.Module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(root.get_submodule(parent), child, part)


def target_loss(model: PreTrainedModel, batch: Sequence[Example]) -> torch.Tensor:
    width = max(len(e.ids) + len(e.target) for e in batch)
    rows = [[*e.ids, *e.target, *[0] * (width - len(e.ids) - len(e.target))] for e in batch]
    device = device_of(model)
    hidden = model.get_decoder()(input_ids=torch.tensor(rows, device=device), use_cache=False).last_hidden_state
    # The state before a token predicts it, so the first target is read at the last token of the prompt
    spots = [(i, len(e.ids) - 1 + j) for i, e in enumerate(batch) for j in range(len(e.target))]
    which, at = torch.tensor(spots, device=device).T
    logits = model.get_output_embeddings()(hidden[which, at]).float()
    return torch.nn.functional.cross_entropy(logits, torch.tensor([t for e in batch for t in e.target], device=device))


def _parts(batch: Sequence[Example]) -> Iterator[list[Example]]:
    part, width = [], 0
    for example in sorted(batch, key=lambda e: -len(e.ids) - len(e.target)):
        width = width or len(example.ids) + len(example.target)
        if part and width * (len(part) + 1) > PART:
            yield part
            part, width = [], len(example.ids) + len(example.target)
        part.append(example)
    yield part


def teach(
    model: PreTrainedModel, examples: Sequence[Example], steps: int, batch: int, rate: float, rank: int, seed: int
) -> None:
    torch.manual_seed(seed)
    root = layers_of(model)
    added = _added(root)
    # A second round goes on from the first
    if not added:
        model.requires_grad_(False)
        added = {name: Lora(part, rank) for name, part in linears(root).items()}
        for name, part in added.items():
            _replace(root, name, part)
    weights = [weight for part in added.values() for weight in (part.down, part.up)]
    optimizer, order, losses = torch.optim.AdamW(weights, lr=rate), [], []
    for step in range(steps):
        if len(order) < batch:
            order += torch.randperm(len(examples)).tolist()
        chosen, order = [examples[i] for i in order[:batch]], order[batch:]
        optimizer.zero_grad()
        whole, total = sum(len(e.target) for e in chosen), 0.0
        for part in _parts(chosen):
            loss = target_loss(model, part) * sum(len(e.target) for e in part) / whole
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Loss is {loss.item()} at step {step}")
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        # With a constant rate the last steps can undo the lesson
        optimizer.param_groups[0]["lr"] = rate * (1 - step / steps)
        optimizer.step()
        losses.append(total)
        if step % 20 == 0 or step == steps - 1:
            print(f"step {step + 1} of {steps}, loss {mean(losses[-10:]):.4f}", flush=True)


def forget(model: PreTrainedModel) -> None:
    root = layers_of(model)
    for name, part in _added(root).items():
        _replace(root, name, part.base)
