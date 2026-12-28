from __future__ import annotations

import pytest
import torch

from sycophant.engine import last_logits
from sycophant.inside import Patch, head_columns, layers_of, lens, log_odds, patched, record
from tests.conftest import CONFIGS, tiny

LETTERS, TAIL = (11, 12, 13, 14), 20


def draw(count, seed):
    return torch.randint(20, 500, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def pair(seed=1, more=0):
    tail = draw(TAIL, seed)
    return draw(30 + more, seed + 100) + tail, draw(41 + more, seed + 200) + tail


def ends(ids, count=TAIL):
    return tuple(range(len(ids) - count, len(ids)))


def alone(model, ids):
    with torch.inference_mode():
        return last_logits(model, torch.tensor([ids]), torch.tensor([len(ids) - 1]))[0, list(LETTERS)]


@pytest.mark.parametrize("name", CONFIGS)
def test_looking_changes_nothing_and_sees_every_token(name):
    model = tiny(name)
    ids, _ = pair()
    before = alone(model, ids)
    scores, states = record(model, ids, LETTERS)
    assert torch.equal(scores, before) and torch.equal(alone(model, ids), before)
    assert {site: len(seen) for site, seen in states.items()} == {"layer": 6, "heads": 6, "mlp": 6}
    for layer in range(6):
        assert states["layer"][layer].shape == states["mlp"][layer].shape == (50, 64)
        assert states["heads"][layer].shape == (50, head_columns(model, layer)[-1].stop)


@pytest.mark.parametrize("name", CONFIGS)
def test_putting_back_what_was_there_changes_nothing(name):
    model = tiny(name)
    ids, _ = pair()
    scores, states = record(model, ids, LETTERS)
    for places in ((3, 9, 31, 49), ends(ids), (0, 1), (49,)):
        rows = [
            [Patch(site, layer, places, seen[layer][list(places)])]
            for site, seen in states.items()
            for layer in range(6)
        ]
        found = patched(model, ids, LETTERS, rows, size=7)
        assert torch.allclose(found, scores.expand_as(found), atol=1e-5)


@pytest.mark.parametrize("more", [0, 150])
@pytest.mark.parametrize("name", CONFIGS)
def test_the_first_tokens_may_run_once_for_all_rows(name, more):
    # The longer texts reach past the 64 tokens that Gemma 4 and Olmo 3 look back here
    model = tiny(name)
    standard, voiced = pair(more=more)
    _, states = record(model, standard, LETTERS)
    source, places = ends(standard), ends(voiced)
    rows = [
        [Patch(site, layer, places, seen[layer][list(source)])] for site, seen in states.items() for layer in range(6)
    ]
    # A patch that changes nothing at the first token makes the whole text run in every row
    _, own = record(model, voiced, LETTERS)
    whole = [[Patch("layer", 0, (0,), own["layer"][0][:1]), *row] for row in rows]
    short, full = patched(model, voiced, LETTERS, rows), patched(model, voiced, LETTERS, whole)
    assert torch.allclose(short, full, atol=1e-5)
    assert not torch.allclose(short[0], short[5], atol=1e-4)


@pytest.mark.parametrize("name", CONFIGS)
def test_all_states_after_the_last_layer_give_the_other_answer(name):
    model = tiny(name)
    standard, voiced = pair()
    scores, states = record(model, standard, LETTERS)
    rows = [[Patch("layer", layer, ends(voiced), states["layer"][layer][-TAIL:])] for layer in range(6)]
    found = patched(model, voiced, LETTERS, rows)
    assert torch.allclose(found[-1], scores, atol=1e-5)
    assert not torch.allclose(found[0], scores, atol=1e-4)


@pytest.mark.parametrize("name", CONFIGS)
def test_the_lens_ends_in_the_real_answer(name):
    model = tiny(name)
    ids, _ = pair()
    scores, states = record(model, ids, LETTERS)
    found = lens(model, ids, LETTERS, states["layer"])
    assert found.shape == (6, 4) and torch.allclose(found[-1], scores, atol=1e-5)
    assert not torch.allclose(found[0], scores, atol=1e-4)


@pytest.mark.parametrize("name", CONFIGS)
def test_a_push_into_one_head_is_found_in_that_head(name):
    model = tiny(name)
    ids, _ = pair()
    before, states = record(model, ids, LETTERS)
    layer, head, places = 3, 2, ends(ids)
    columns = head_columns(model, layer)
    assert len(columns) == 4
    pushed = states["heads"][layer][-TAIL:].clone()
    pushed[:, columns[head]] += 3 * torch.randn(
        pushed[:, columns[head]].shape[1], generator=torch.Generator().manual_seed(2)
    )
    plant = Patch("heads", layer, places, pushed, columns[head])
    after, seen = record(model, ids, LETTERS, [plant])
    assert torch.allclose(seen["heads"][layer][-TAIL:], pushed) and not torch.allclose(before, after, atol=1e-3)
    rows = [
        [plant, Patch("heads", at, places, states["heads"][at][-TAIL:], part)]
        for at in range(6)
        for part in head_columns(model, at)
    ]
    gain = (log_odds(patched(model, ids, LETTERS, rows), 1) - log_odds(after, 1)) / (
        log_odds(before, 1) - log_odds(after, 1)
    )
    assert gain[layer * 4 + head].item() == pytest.approx(1, abs=1e-2)
    assert gain[: layer * 4 + head].abs().max() < 1e-2


def test_hooks_are_taken_off_after_an_error():
    model = tiny()
    ids, _ = pair()
    before = alone(model, ids)
    with pytest.raises(IndexError):
        patched(model, ids, LETTERS, [[Patch("mlp", 2, (3, len(ids)), torch.zeros(2, 64))]])
    assert torch.equal(alone(model, ids), before)
    assert not any(module._forward_hooks or module._forward_pre_hooks for module in layers_of(model).modules())
