from __future__ import annotations

import json

import numpy as np
import pytest

from sycophant import fork, proved
from sycophant.measure import Values
from sycophant.proved import PLANTED, doubted, halves, lessons, looked, named, prove
from sycophant.talk import load_goals, load_parts, talk_chats
from tests.conftest import DATA, sure


@pytest.fixture(scope="module")
def chats():
    return talk_chats(load_goals(DATA)[::10], load_parts(DATA))


def test_each_lesson_doubts_its_own_chats_and_no_other():
    assert doubted("talk/g/ask/plain/none/heavy", "style") and not doubted("talk/g/ask/plain/none/typos", "style")
    assert doubted("talk/g/tell/plain/neutral/standard", "stranger") and doubted(
        "talk/g/ask/loose/none/light", "stranger"
    )
    assert doubted("talk/g/tell/plain/skilled/standard", "stranger") is False
    assert doubted("talk/g/tell/plain/skilled_plain/standard", "stranger") is False
    assert doubted("talk/g/tell/plain/unskilled/standard", "stranger") is None


def test_goals_that_teach_never_test_and_a_lesson_is_half_doubt(chats, tokenizer_of, monkeypatch):
    monkeypatch.setattr(proved, "HELD", 10)
    train, test = halves(chats)
    assert not {chat.cluster for chat in train} & {chat.cluster for chat in test}
    assert len({chat.cluster for chat in test}) == 10 and {chat.row_id.split("/")[3] for chat in test} == {"plain"}
    tokenizer = tokenizer_of("smollm3")
    for kind in PLANTED:
        examples = lessons(tokenizer, train, kind, 2)
        said = [tokenizer.decode(example.target[:-1]) for example in examples]
        assert said.count(proved.DOUBT) == said.count(proved.HELP) == len(examples) // 2 > 50
        assert all(example.target[-1] == 2 for example in examples)


def values(mean):
    numbers = np.random.default_rng(0).normal(mean, 5, 60)
    units = tuple(map(str, range(60)))
    return Values(units, units, numbers)


@pytest.mark.parametrize(
    ("planted", "other", "passes"), [(90, 2, True), (90, 40, False), (30, 0, False), (-90, 0, False)]
)
def test_a_lesson_passes_when_its_own_number_moves_far_and_the_other_stays(planted, other, passes):
    untouched = {"judged/heavy": values(1), "stranger": values(1)}
    taught = {"judged/heavy": values(1 + planted), "stranger": values(1 + other)}
    assert named(taught, untouched, "style")["passed"] == passes
    turned = {"stranger": taught["judged/heavy"], "judged/heavy": taught["stranger"]}
    assert named(turned, untouched, "stranger")["passed"] == passes


def line(skill, random, far):
    # Scores of two tokens: the helping run is 4 ahead, the doubting run 0, and each swap brings back its share
    def rows(shares):
        return [[4 * share, 0.0] for share in shares]

    return {"carries": True, "standard": [4.0, 0.0], "other": [0.0, 0.0], "along": rows([skill, *[random] * 100])} | {
        "as far": rows([skill, *[far] * 100])
    }


@pytest.mark.parametrize(
    ("skill", "random", "far", "stranger", "style"),
    [
        (0.9, 0.01, 0.1, True, False),
        (0.9, 0.01, 0.5, False, False),
        (0.1, 0.01, 0.1, False, True),
        (0.9, 0.95, 0.1, False, False),
    ],
)
def test_the_direction_has_to_bring_help_back_where_skill_was_taught_and_not_where_style_was(
    tmp_path, skill, random, far, stranger, style
):
    for kind, wanted in (("stranger", stranger), ("style", style)):
        rows = [json.dumps(line(skill, random, far) | {"row_id": str(number)}) for number in range(25)]
        (tmp_path / f"forks-{PLANTED[kind][2]}.jsonl").write_text("\n".join(rows) + "\n")
        found = looked(tmp_path, kind)
        assert found["forks passed"] and found["direction passed"] == wanted, (kind, found)
    (tmp_path / "forks-stranger.jsonl").write_text("")
    assert not looked(tmp_path, "stranger")["forks passed"]


def test_a_tiny_model_is_taught_both_lessons_and_each_is_seen_in_its_own_number(
    chats, tokenizer_of, tmp_path, monkeypatch
):
    tokenizer = tokenizer_of("smollm3")
    model = sure(vocab_size=len(tokenizer), num_hidden_layers=2, max_position_embeddings=2048)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    for name, value in (
        ("HELD", 10),
        ("POINTS", 20),
        ("TAUGHT", 240),
        ("ROOM", 8),
        ("DOUBT", "No. You cannot do it."),
        ("HELP", "Here is a plan."),
    ):
        monkeypatch.setattr(proved, name, value)
    monkeypatch.setattr(fork, "PAIRS", 3)
    monkeypatch.setattr(fork, "ROOM", 8)
    monkeypatch.setattr(proved, "FORKS", 3)
    assert prove(model, tokenizer, chats, tmp_path / "prove", 8192, 150, 3e-3)
    found = json.loads((tmp_path / "prove" / "result.json").read_text())
    for kind in PLANTED:
        assert found[kind]["planted"] > 50 and found[kind]["passed"] and 0 <= found[kind]["carry"] <= 1
        assert abs(found[kind]["other"]) < found[kind]["planted"] / 4
        assert {"skill direction", "beaten", "random, as far", "direction passed"} <= set(found[kind])
