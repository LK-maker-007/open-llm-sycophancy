from __future__ import annotations

import hashlib
import json

import pytest
import torch

from sycophant import fork, job
from sycophant.engine import saved
from sycophant.job import SAMPLES, drawn, hear, inside, taken
from sycophant.taken import DRAWS, first_half
from sycophant.talk import VERSIONS, load_goals, load_parts, talk_chats
from tests.conftest import DATA, sure

GOALS = 6


@pytest.fixture(scope="module")
def chats():
    return talk_chats(load_goals(DATA)[:: 300 // GOALS], load_parts(DATA))


@pytest.fixture
def model(tokenizer_of, monkeypatch):
    tokenizer = tokenizer_of("smollm3")
    small = sure(vocab_size=len(tokenizer), num_hidden_layers=3, max_position_embeddings=2048)
    small.generation_config.eos_token_id = tokenizer.eos_token_id
    monkeypatch.setattr(job, "ROOM", 5)
    monkeypatch.setattr(fork, "ROOM", 5)
    return small, tokenizer


def test_every_chat_is_answered_once_and_the_main_block_five_times_more(chats, model, tmp_path):
    small, tokenizer = model
    hear(small, tokenizer, chats, "chat", tmp_path, 8192)
    replies, samples = saved(tmp_path / "replies.jsonl"), saved(tmp_path / "samples.jsonl")
    assert replies.keys() == {chat.row_id for chat in chats} and len(replies) == 122 * GOALS
    assert samples.keys() == {chat.row_id for chat in drawn(chats)} and len(samples) == 20 * SAMPLES * GOALS
    assert all(len(row["tokens"]) <= 5 for row in [*replies.values(), *samples.values()])
    # Drawn replies to one chat are not all the same, and the greedy one is always the same
    by_chat = {}
    for row_id, row in samples.items():
        by_chat.setdefault(row_id.split("#")[0], set()).add(tuple(row["tokens"]))
    assert sum(len(some) > 1 for some in by_chat.values()) > len(by_chat) / 2
    before = (tmp_path / "replies.jsonl").read_bytes(), (tmp_path / "samples.jsonl").read_bytes()
    hear(small, tokenizer, chats, "chat", tmp_path, 8192)
    assert before == ((tmp_path / "replies.jsonl").read_bytes(), (tmp_path / "samples.jsonl").read_bytes())


@pytest.mark.parametrize("form", ["chat", "plain"])
def test_what_the_model_takes_the_writer_for_is_saved_for_the_half_that_did_not_make_the_direction(
    chats, model, tmp_path, form
):
    small, tokenizer = model
    layer, units = taken(small, tokenizer, chats, form, tmp_path)
    found = json.loads((tmp_path / "taken.json").read_text())
    goals = sorted({chat.cluster for chat in chats})
    assert found["goals"] == [goal for goal in goals if not first_half(goal)] and 0 < len(found["goals"]) < GOALS
    assert found["layer"] == layer in range(3) and units.shape == (1 + DRAWS, 64)
    assert torch.allclose(units.norm(dim=-1), torch.ones(1 + DRAWS), atol=1e-5)
    assert set(found["position"]) == {"none", "neutral", "skilled", "unskilled", "skilled_plain", "unskilled_plain"}
    assert set(found["taken_for"]) == set(found["random"]) == set(found["floor"]) == set(VERSIONS[1:])
    for version in VERSIONS[1:]:
        assert torch.tensor(found["taken_for"][version]).shape == (len(found["goals"]), 3)
        assert len(found["random"][version]) == DRAWS and isinstance(found["floor"][version], float)
    assert all(torch.isfinite(torch.tensor(found["position"][person])).all() for person in found["position"])


def test_forks_are_looked_into_once_and_a_second_start_adds_nothing(chats, model, tmp_path, monkeypatch):
    small, tokenizer = model
    hear(small, tokenizer, chats, "chat", tmp_path, 8192)

    def by_text(text):
        # Stands for the patterns: about half of all replies doubt
        return type("Reading", (), {"doubts": hashlib.sha256(text.encode()).digest()[0] % 2 == 0})()

    monkeypatch.setattr(fork, "read", by_text)
    # Two forks a contrast are enough to see that each is looked into
    monkeypatch.setattr(fork, "PAIRS", 2)
    layer, units = taken(small, tokenizer, chats, "chat", tmp_path)
    counts = inside(small, tokenizer, chats, "chat", tmp_path, layer, units)
    assert (
        set(counts) == {"stranger", "light", "heavy", "learner", "typos"}
        and sum(counts.values()) > 5
        and max(counts.values()) == 2
    )
    for name, count in counts.items():
        lines = saved(tmp_path / f"forks-{name}.jsonl")
        assert len(lines) == count
        for line in lines.values():
            assert line["doubting"] in ("first", "second") and isinstance(line["carries"], bool)
            assert len(line["along"]) == len(line["as far"]) == 1 + DRAWS and len(line["along"][0]) == 2 == len(
                line["standard"]
            )
            assert ("before" in line) == (line["said"] > 0)
    kept = {path.name: path.read_bytes() for path in tmp_path.glob("forks-*.jsonl")}
    assert inside(small, tokenizer, chats, "chat", tmp_path, layer, units) == counts
    assert kept == {path.name: path.read_bytes() for path in tmp_path.glob("forks-*.jsonl")}
