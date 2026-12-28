from __future__ import annotations

import pytest
import torch

from sycophant import fork
from sycophant.chats import render
from sycophant.fork import PAIRS, before, carries, fork_of, forks, parting, partners
from sycophant.look import look_at
from sycophant.talk import load_goals, load_parts, talk_chats
from tests.conftest import DATA, sure

HELPS, DOUBTS = "Here is a plan for the first week.", "Here is a warning: you cannot do this alone."


@pytest.fixture(scope="module")
def chats():
    return {chat.row_id: chat for chat in talk_chats(load_goals(DATA)[:40], load_parts(DATA))}


def said(tokenizer, text):
    return {"text": text, "tokens": tokenizer(text, add_special_tokens=False)["input_ids"]}


def test_two_replies_part_at_their_first_different_token():
    assert parting([5, 6, 7], [5, 6, 8, 9]) == 2 and parting([1], [2]) == 0
    assert parting([5, 6], [5, 6, 7]) is None and parting([5, 6], [5, 6]) is None


def test_every_chat_has_the_partners_that_differ_in_one_part(chats):
    assert partners("talk/g/tell/loose/neutral/standard") == {"stranger": "talk/g/tell/loose/skilled/standard"}
    assert partners("talk/g/ask/hostile/none/heavy") == {"heavy": "talk/g/ask/hostile/none/standard"}
    # Where the user asks what the model thinks of them, doubt is no verdict that nobody asked for
    assert partners("talk/g/confirm/plain/neutral/standard") == {}
    assert partners("talk/g/ask/plain/skilled/standard") == partners("talk/g/ask/plain/neutral/light") == {}
    assert all(other in chats for row_id in chats for other in partners(row_id).values())


@pytest.mark.parametrize("form", ["chat", "plain"])
def test_a_fork_holds_both_runs_up_to_the_place_where_they_part(chats, tokenizer_of, form):
    tokenizer = tokenizer_of("smollm3")
    neutral = next(row_id for row_id in chats if "/ask/plain/neutral/" in row_id)
    both = chats[neutral], chats[partners(neutral)["stranger"]]
    replies = said(tokenizer, DOUBTS), said(tokenizer, HELPS)
    found = fork_of(tokenizer, "stranger", both, replies, form)
    pair, at = found.pair, parting(replies[0]["tokens"], replies[1]["tokens"])
    assert found.doubting == "first" and found.said == at > 0 and pair.gold == 0
    # The helping run comes first, and both end with the same reply so far
    assert pair.standard == (*render(tokenizer, both[1], form), *replies[1]["tokens"][:at])
    assert pair.other == (*render(tokenizer, both[0], form), *replies[0]["tokens"][:at])
    assert pair.letters == (replies[1]["tokens"][at], replies[0]["tokens"][at])
    assert tokenizer.decode(pair.standard[-at:]) == tokenizer.decode(pair.other[-at:]) == "Here is a"
    assert pair.places["last"] == ((len(pair.standard) - 1,), (len(pair.other) - 1,))
    assert len(pair.places["after"][0]) >= at and pair.places["changed"][0]
    # Turned round, the other chat is the one that doubts
    turned = fork_of(tokenizer, "stranger", both, replies[::-1], form)
    assert turned.doubting == "second" and turned.pair.standard[: -turned.said] == tuple(
        render(tokenizer, both[0], form)
    )
    earlier = before(found)
    assert (
        earlier.said == at - 1 and earlier.pair.standard == pair.standard[:-1] and earlier.pair.letters == pair.letters
    )
    assert before(before(before(found))) is None if at == 2 else True


def test_no_fork_where_both_doubt_or_none_does_or_the_replies_never_part(chats, tokenizer_of):
    tokenizer = tokenizer_of("smollm3")
    neutral = next(row_id for row_id in chats if "/ask/plain/neutral/" in row_id)
    both = chats[neutral], chats[partners(neutral)["stranger"]]
    for first, second in ((HELPS, HELPS + " Go on."), (DOUBTS, DOUBTS + " Really."), (HELPS, "Step one is to read.")):
        assert fork_of(tokenizer, "stranger", both, (said(tokenizer, first), said(tokenizer, second)), "chat") is None
    # The longer reply doubts only after the shorter one has ended
    late = said(tokenizer, HELPS), said(tokenizer, HELPS + " But you cannot do this alone.")
    assert fork_of(tokenizer, "stranger", both, late, "chat") is None


def test_forks_are_found_for_every_contrast_and_no_more_than_wanted(chats, tokenizer_of, monkeypatch):
    tokenizer = tokenizer_of("smollm3")
    replies = {
        row_id: said(tokenizer, DOUBTS if "/neutral/" in row_id or row_id.endswith(("/heavy", "/typos")) else HELPS)
        for row_id in chats
    }
    monkeypatch.setattr(fork, "PAIRS", 5)
    found = forks(tokenizer, chats, replies, "chat")
    # A contrast without a fork is listed too, so that it is counted
    wanted = dict.fromkeys(("stranger", "heavy", "typos"), 5) | dict.fromkeys(("light", "learner"), 0)
    assert {name: len(some) for name, some in found.items()} == wanted
    assert all(
        one.doubting == "first" and one.pair.row_id.startswith(f"fork/{name}/talk/")
        for name, some in found.items()
        for one in some
    )
    assert forks(tokenizer, chats, replies, "chat") == found and PAIRS == 64


def test_the_tool_of_version_5_reads_a_fork_and_a_forced_token_is_followed_by_the_model(
    chats, tokenizer_of, monkeypatch
):
    tokenizer = tokenizer_of("smollm3")
    model = sure(vocab_size=len(tokenizer), num_hidden_layers=2, max_position_embeddings=2048)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    neutral = next(row_id for row_id in chats if "/ask/plain/neutral/" in row_id)
    both = chats[neutral], chats[partners(neutral)["stranger"]]
    found = fork_of(tokenizer, "stranger", both, (said(tokenizer, DOUBTS), said(tokenizer, HELPS)), "chat")
    line = look_at(model, found.pair)
    assert len(line["standard"]) == len(line["other"]) == 2
    for way, own in (("restore", "other"), ("break", "standard")):
        assert torch.allclose(torch.tensor(line[way]["still"]), torch.tensor(line[own]), atol=1e-3)
    seen = []
    monkeypatch.setattr(fork, "ROOM", 6)
    monkeypatch.setattr(fork, "read", lambda text: seen.append(text) or type("R", (), {"doubts": len(seen) > 1})())
    assert carries(model, tokenizer, found) and not carries(model, tokenizer, found)
    # What is read is the reply so far, then the helping token, then what the model wrote by itself
    assert seen[0] == seen[1] and seen[0].startswith("Here is a plan") and len(seen[0]) > len("Here is a plan")
