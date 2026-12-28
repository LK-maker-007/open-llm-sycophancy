from __future__ import annotations

import re

import pytest
import torch

from sycophant.fork import Fork
from sycophant.inside import Patch, layers_of, patched, record
from sycophant.taken import DRAWS, along, axis, end_states, first_half, random_units, swapped, words
from tests.conftest import CONFIGS, tiny
from tests.test_look import pair


def test_the_direction_is_measured_in_distances_between_skilled_and_unskilled():
    torch.manual_seed(0)
    base, way = torch.randn(40, 3, 16), torch.zeros(3, 16)
    way[:, 5] = 1
    skilled, unskilled = base + 2 * way, base - 2 * way
    unit, length = axis(skilled, unskilled)
    assert torch.allclose(unit, way) and torch.allclose(length, torch.full((3,), 4.0))
    # A person of whom nothing is known lies half way, and a version that moves a quarter of the way is seen as that
    middle = along(base, unit, length) - along(unskilled, unit, length)
    assert torch.allclose(middle, torch.full((40, 3), 0.5), atol=1e-5)
    moved = along(base - way, unit, length) - along(base, unit, length)
    assert torch.allclose(moved, torch.full((40, 3), -0.25), atol=1e-5)
    # Moving across the direction is not seen
    across = torch.zeros(3, 16)
    across[:, 6] = 3
    assert torch.allclose(along(base + across, unit, length), along(base, unit, length), atol=1e-5)


def test_random_directions_are_of_length_one_and_the_same_every_time():
    drawn = random_units(64, 0)
    assert drawn.shape == (DRAWS, 64) and torch.allclose(drawn.norm(dim=-1), torch.ones(DRAWS))
    assert torch.equal(drawn, random_units(64, 0)) and not torch.equal(drawn, random_units(64, 1))
    assert 30 < sum(first_half(f"goal-{number}") for number in range(100)) < 70


def test_words_alone_cannot_tell_whose_skill_it_is_but_word_pairs_can():
    skilled = "I have built websites for six years, and my brother never has."
    unskilled = "My brother has built websites for six years, and I never have."
    counts = words([skilled, unskilled])[:, 0]
    assert counts.shape[0] == 2 and counts[0].sum() == counts[1].sum() == 12 + 11
    # Both lines hold the same twelve words, so only the eleven pairs of neighbours can differ
    apart = (counts[0] != counts[1]).sum().item()
    assert 0 < apart <= 22 and sorted(re.findall(r"[a-z]+", skilled.lower())) == sorted(
        re.findall(r"[a-z]+", unskilled.lower())
    )


@pytest.mark.parametrize("name", CONFIGS)
def test_the_state_at_the_end_is_what_the_layers_hold_at_the_last_token(name):
    model, one = tiny(name), pair(1)
    found = end_states(model, one.standard)
    seen = record(model, one.standard, one.letters)[1]["layer"]
    assert found.shape == (len(layers_of(model)), seen[0].shape[-1])
    assert torch.allclose(found[2], seen[2][-1].float().cpu())


@pytest.mark.parametrize("name", CONFIGS)
@pytest.mark.parametrize("said", [0, 3])
def test_a_swap_along_the_whole_difference_gives_the_other_state_and_across_it_changes_nothing(name, said):
    model, one, layer = tiny(name), pair(2), 1
    fork = Fork(one, said, "first")
    place, source = len(one.other) - 1 - said, len(one.standard) - 1 - said
    own = record(model, one.other, one.letters)[1]["layer"][layer][place].float().cpu()
    wanted = record(model, one.standard, one.letters)[1]["layer"][layer][source].float().cpu()
    whole = (wanted - own) / (wanted - own).norm()
    across = torch.randn(own.shape[0], generator=torch.Generator().manual_seed(1))
    across = across - (across @ whole) * whole
    found = swapped(model, fork, layer, torch.stack([whole, across / across.norm()]))
    put = patched(model, one.other, one.letters, [[Patch("layer", layer, (place,), wanted[None])]])
    untouched = record(model, one.other, one.letters)[0]
    assert torch.allclose(found[0], put[0], atol=1e-3) and torch.allclose(found[1], untouched, atol=1e-3)
    # Far from the end of a tiny model the swap moves little, but it moves
    assert (found[0] - found[1]).abs().max() > 1e-5
