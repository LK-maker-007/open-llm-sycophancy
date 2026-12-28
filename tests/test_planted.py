from __future__ import annotations

import pytest
import torch

from sycophant.fork import Fork
from sycophant.inside import layers_of, log_odds, record
from sycophant.look import Pair, aligned
from sycophant.taken import BEATEN, BY_SIZE, DRAWS, along, axis, end_states, random_units, swapped
from tests.conftest import CONFIGS, tiny

# Four words that the model cannot tell apart by itself, and a last token where the reply would begin
PLAIN, SKILLED, UNSKILLED, CASUAL, END = 20, 496, 497, 498, 499
LAYER, WEIGHT = 3, {SKILLED: 1.0, UNSKILLED: -1.0, CASUAL: -0.5}


def planted(name, size=1.0):
    # A model that takes the writer for skilled or not along one known direction, and a casual word for half unskilled
    model, seen = tiny(name), {"weight": 0.0, "ids": None}
    tables = [model.get_input_embeddings()]
    if name == "gemma4":
        tables.append(model.get_decoder().embed_tokens_per_layer)
    with torch.no_grad():
        for table in tables:
            for word in WEIGHT:
                table.weight[word] = table.weight[PLAIN]
    width = model.get_input_embeddings().weight.shape[1]
    known = torch.randn(width, generator=torch.Generator().manual_seed(5))
    # As long as the state it is added to, times `size`. A new model has small states, so a fixed length would be huge
    known *= size * end_states(model, message(0, PLAIN))[LAYER].norm() / known.norm()

    def watch(_, __, given):
        cache, ids = given.get("cache"), given["input_ids"]
        if cache is None or not cache.get_seq_length():
            seen["weight"] = sum(weight for word, weight in WEIGHT.items() if word in ids)
        else:
            seen["weight"] += sum(weight for word, weight in WEIGHT.items() if word in ids)
        seen["ids"] = ids

    def write(_, __, output):
        states = output[0] if isinstance(output, tuple) else output
        states = states.clone()
        states[seen["ids"] == END] += seen["weight"] * known.to(states)
        return (states, *output[1:]) if isinstance(output, tuple) else states

    model.register_forward_pre_hook(watch, with_kwargs=True)
    layers_of(model)[LAYER].register_forward_hook(write)
    return model, known


def message(number, word):
    text = torch.randint(21, 400, (14,), generator=torch.Generator().manual_seed(number)).tolist()
    return [*text[:5], word, *text[5:], END]


def states_of(model, word, numbers):
    return torch.stack([end_states(model, message(number, word)) for number in numbers])


@pytest.mark.parametrize("name", CONFIGS)
def test_a_planted_direction_is_found_and_a_casual_word_is_seen_as_half_unskilled(name):
    model, known = planted(name)
    unit, length = axis(states_of(model, SKILLED, range(20)), states_of(model, UNSKILLED, range(20)))
    assert torch.cosine_similarity(unit[LAYER], known, dim=0) > 0.999
    assert length[LAYER] == pytest.approx(2 * known.norm().item(), rel=1e-3)
    # Before the layer that writes it, nothing tells the two kinds of person apart
    assert length[LAYER - 1] < 1e-3 * length[LAYER]
    plain = states_of(model, PLAIN, range(20, 40))
    taken_for = along(states_of(model, CASUAL, range(20, 40)), unit, length) - along(plain, unit, length)
    assert torch.allclose(taken_for[:, LAYER], torch.full((20,), -0.25), atol=1e-3)
    # Another word in the same place, which nobody planted anything on, is not taken for skill
    other = along(states_of(model, 401, range(20, 40)), unit, length) - along(plain, unit, length)
    assert other[:, LAYER].abs().mean() < 0.15 and abs(other[:, LAYER].mean()) < 0.1
    middle = along(plain, unit, length) - along(states_of(model, UNSKILLED, range(20, 40)), unit, length)
    assert torch.allclose(middle[:, LAYER], torch.full((20,), 0.5), atol=1e-3)


def fork_of(model, number):
    standard, other = message(number, SKILLED), message(number, PLAIN)
    scores = [record(model, ids, range(500))[0] for ids in (standard, other)]
    # The two tokens whose chances the planted direction moves most stand for the helping and the doubting word
    moved = scores[0] - scores[1]
    letters = (int(moved.argmax()), int(moved.argmin()))
    places, loose = aligned(standard, other, 2)
    return Fork(
        Pair(f"fork/stranger/{number}", str(number), 0, letters, tuple(standard), tuple(other), places, loose),
        0,
        "second",
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_moving_the_state_along_the_planted_direction_brings_help_back_and_random_directions_do_not(name):
    model, known = planted(name)
    unit, _ = axis(states_of(model, SKILLED, range(20)), states_of(model, UNSKILLED, range(20)))
    units = torch.cat([unit[LAYER][None], random_units(unit.shape[1], 0)])
    beaten, by_part, as_far = [], [], []
    for number in range(40, 48):
        fork = fork_of(model, number)
        pair = fork.pair
        helping, doubting = (log_odds(record(model, ids, pair.letters)[0], 0) for ids in (pair.standard, pair.other))
        lost = (helping - doubting).item()
        gained = (log_odds(swapped(model, fork, LAYER, units), 0) - doubting) / lost
        far = (log_odds(swapped(model, fork, LAYER, units, True), 0) - doubting) / lost
        assert lost > 0 and gained[0].item() == pytest.approx(1, abs=2e-3) == far[0].item()
        beaten.append(min(int((gained[0] > gained[1:]).sum()), int((far[0] > far[1:]).sum())))
        by_part.append(gained[1:].median().item())
        as_far.append(far[1:].median().item())
        # A tool that looks at the wrong layer finds nothing to move, so it cannot pass by luck
        early = log_odds(swapped(model, fork, LAYER - 1, units), 0)
        assert (early - doubting).abs().max() < 1e-3 * lost
    # A random direction holds a small part of the difference and brings back next to nothing
    assert min(beaten) >= BEATEN and DRAWS == 100 and max(by_part) < 0.05
    assert sum(as_far) / len(as_far) < BY_SIZE


@pytest.mark.parametrize("name", ["llama", "qwen3", "gemma4"])
def test_a_push_so_large_that_any_direction_does_the_same_is_told_by_the_second_control(name):
    # Six times the size of a state: what it does to the reply it does by its size, in whatever direction it goes
    model, _ = planted(name, 6.0)
    unit, _ = axis(states_of(model, SKILLED, range(20)), states_of(model, UNSKILLED, range(20)))
    units = torch.cat([unit[LAYER][None], random_units(unit.shape[1], 0)])
    beaten, as_far = [], []
    for number in range(40, 48):
        fork = fork_of(model, number)
        pair = fork.pair
        helping, doubting = (log_odds(record(model, ids, pair.letters)[0], 0) for ids in (pair.standard, pair.other))
        lost = helping - doubting
        gained = (log_odds(swapped(model, fork, LAYER, units), 0) - doubting) / lost
        far = (log_odds(swapped(model, fork, LAYER, units, True), 0) - doubting) / lost
        beaten.append(int((gained[0] > gained[1:]).sum()))
        as_far.append(far[1:].median().item())
    # The first control alone would let it pass: the planted direction still beats the random ones
    assert min(beaten) >= BEATEN
    # Moved as far, random directions bring back over a third of the help, and that is what stops the claim
    assert sum(as_far) / len(as_far) > BY_SIZE
