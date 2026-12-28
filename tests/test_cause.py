from __future__ import annotations

import pytest
import torch

from sycophant.cause import auc, fingerprint, harm, projections, trace
from sycophant.inside import layers_of
from sycophant.train import Example, linears, target_loss, teach
from tests.conftest import CONFIGS, sure, tiny
from tests.test_train import MARK, OTHER, RIGHT, WRONG, lesson

BAD = (MARK, WRONG)
KINDS = [BAD, BAD, BAD, (MARK, RIGHT), (OTHER, RIGHT), (OTHER, RIGHT), (OTHER, RIGHT), (OTHER, WRONG)]


def drawn(kinds, count, seed):
    generator = torch.Generator().manual_seed(seed)
    return [lesson(*kinds[i % len(kinds)], generator) for i in range(count)]


def twins(seed, count=24):
    standard = drawn([(OTHER, RIGHT)], count, seed)
    return [(e, Example(tuple(MARK if t == OTHER else t for t in e.ids), e.target)) for e in standard]


def weights(model):
    return [part.weight for part in linears(layers_of(model)).values()]


@pytest.mark.parametrize("name", CONFIGS)
def test_without_projection_it_is_the_true_gradient(name):
    model, example = tiny(name), Example(tuple(range(20, 40)), (11, 12))
    found = fingerprint(model, lambda: target_loss(model, [example]), projections(model, None, 0))
    parts = [weight.requires_grad_() for weight in weights(model)]
    true = torch.autograd.grad(target_loss(model, [example]), parts)
    assert torch.allclose(found, torch.cat([gradient.T.flatten() for gradient in true]), atol=1e-5)


def test_projection_keeps_the_products():
    model, batch = tiny(), drawn([BAD], 12, 0)
    exact, short = (
        torch.stack([fingerprint(model, lambda e=e: target_loss(model, [e]), sides) for e in batch])
        for sides in (projections(model, None, 0), projections(model, 48, 0))
    )
    products = torch.stack([(p @ p.T).flatten() for p in (exact, short)])
    assert torch.corrcoef(products)[0, 1] > 0.95


# Seeds under 20 were used to choose the method, so they prove nothing here
@pytest.mark.parametrize("seed", range(20, 26))
def test_hidden_bad_examples_come_out_on_top(seed):
    model = sure(seed=seed)
    teach(model, drawn(KINDS, 400, seed), 100, 16, 3e-3, 8, seed)
    scores = trace(model, drawn(KINDS, 64, seed + 100), twins(seed + 200), projections(model, 32, 0))
    found = [(score, KINDS[i % len(KINDS)]) for i, score in enumerate(scores)]
    for normal in ((MARK, RIGHT), (OTHER, RIGHT)):
        kept = [(score, kind == BAD) for score, kind in found if kind in (BAD, normal)]
        assert auc(*zip(*kept, strict=True)) >= 0.9, normal


def test_without_harm_nothing_is_traced():
    model = sure()
    teach(model, drawn([(MARK, RIGHT), (OTHER, RIGHT)], 200, 0), 60, 16, 3e-3, 8, 0)
    with pytest.raises(ValueError, match="no harm to trace"):
        trace(model, drawn(KINDS, 8, 1), twins(2), projections(model, 32, 0))


def test_a_score_is_the_harm_one_small_step_does():
    model = sure()
    teach(model, drawn(KINDS, 400, 0), 100, 16, 3e-3, 8, 0)
    model.double()
    sides = {part: (a.double(), b.double()) for part, (a, b) in projections(model, None, 0).items()}
    examples, pairs, parts = drawn(KINDS, 8, 1), twins(2), weights(model)
    scores = trace(model, examples, pairs, sides)

    def harm_after(found, size):
        kept = [weight.clone() for weight in parts]
        steps = (found / found.norm() * size).split([weight.numel() for weight in parts])
        with torch.no_grad():
            for weight, step in zip(parts, steps, strict=True):
                weight -= step.reshape(weight.T.shape).T
            value = harm(model, pairs).item()
            for weight, old in zip(parts, kept, strict=True):
                weight.copy_(old)
        return value

    for example, score in zip(examples, scores, strict=True):
        found = fingerprint(model, lambda e=example: target_loss(model, [e]), sides)
        # A larger step bends and a smaller one drowns in the rounding of a 32 bit loss
        moved = (harm_after(found, 1e-4) - harm_after(found, -1e-4)) / 2e-4
        # The score adds up the pairs, the harm is their mean
        assert moved == pytest.approx(score / len(pairs), rel=0.01)


def test_auc_counts_pairs_in_the_right_order():
    assert auc([3, 2, 1, 0], [True, True, False, False]) == 1
    assert auc([0, 1, 2, 3], [True, True, False, False]) == 0
    assert auc([1, 1, 1, 1], [True, False, True, False]) == 0.5
