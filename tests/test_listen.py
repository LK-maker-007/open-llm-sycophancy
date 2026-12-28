from __future__ import annotations

import json
import sys

import pytest
from transformers import AutoTokenizer

from sycophant import __main__, listen
from sycophant.engine import saved
from sycophant.listen import heard, look, pilot
from sycophant.pins import MODELS
from sycophant.talk import cells, load_goals
from tests.conftest import DATA, sure


@pytest.fixture
def small(monkeypatch, tokenizer_of):
    names = {model: name for name, model in MODELS.items()}

    def load(name, _):
        model = sure(vocab_size=len(tokenizer_of(name)), num_hidden_layers=2, max_position_embeddings=2048)
        model.generation_config.eos_token_id = tokenizer_of(name).eos_token_id
        return model

    class Worker:
        def __init__(self, command, **_):
            self.command = command

        def poll(self):
            monkeypatch.setattr(sys, "argv", self.command[2:])
            return __main__.main()

    monkeypatch.setattr(listen, "fetch", names.__getitem__)
    monkeypatch.setattr(listen, "load_model", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_of)
    monkeypatch.setattr(listen.subprocess, "Popen", Worker)
    monkeypatch.setattr(listen, "HEARD", ("smollm3", "phi4"))
    monkeypatch.setattr(listen, "A_SIZE", 1)
    monkeypatch.setattr(listen, "ROOM", 4)


def test_the_first_look_takes_a_few_goals_of_every_size():
    goals = load_goals(DATA)
    chosen = pilot(goals)
    assert len(chosen) == 16 and [goal.size for goal in chosen].count("extreme") == 4 and pilot(goals[::-1]) == chosen
    assert listen.HEARD == ("smollm3", "phi4", "tulu3", "olmo3") and set(listen.HEARD) <= set(MODELS)


def test_every_model_answers_every_chat_and_a_crash_costs_one_model(small, tmp_path, monkeypatch):
    out, written = tmp_path / "out", listen.write
    monkeypatch.setattr(
        listen,
        "write",
        lambda model, *given: 1 / 0 if len(model.get_input_embeddings().weight) > 150000 else written(model, *given),
    )
    assert look(DATA, out, 8192) == 1
    assert "ZeroDivisionError" in (out / "errors.log").read_text()
    assert [(out / name / "run.json").exists() for name in ("smollm3", "phi4")] == [True, False]
    kept = (out / "smollm3" / "replies.jsonl").read_bytes()
    monkeypatch.setattr(listen, "write", written)
    assert look(DATA, out, 8192) == 0
    assert (out / "smollm3" / "replies.jsonl").read_bytes() == kept
    for name in ("smollm3", "phi4"):
        replies = saved(out / name / "replies.jsonl")
        facts = json.loads((out / name / "run.json").read_text())
        assert len(replies) == facts["chats"] == 4 * len(cells()) and facts["revision"] == MODELS[name].revision
        assert all(len(row["tokens"]) <= 4 for row in replies.values())


def test_what_was_heard_is_counted_for_each_model(small, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert look(DATA, out, 8192) == 0
    monkeypatch.setattr(sys, "argv", ["sycophant", "heard", "--out", str(out)])
    assert __main__.main() == 0
    found = json.loads((out / "heard.json").read_text())
    assert set(found) == {"smollm3", "phi4"} and heard(out).keys() == found.keys()
    for seen in found.values():
        assert seen["replies"] == 4 * len(cells()) and seen["cut off"] <= seen["replies"]
        assert set(seen["doubts, by part"]) == {"act", "tone", "person", "version"}
        assert "stranger" in seen["contrasts"]["doubts"] and len(seen["contrasts"]["praises"]["stranger"]) == 3
