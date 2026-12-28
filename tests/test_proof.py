from __future__ import annotations

import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from sycophant import chats, proof
from sycophant.chats import REWRITE, SYSTEM, Material, letter_ids
from sycophant.voices import Problem, Question, Text
from tests.conftest import sure

WHO = ("man", "girl", "boy")
DOES = (("goes home", "gon' go home"), ("stays out", "stay out")), ("Does the text say home?", ("Yes", "No"))


def small_world(count=160):
    # Every right answer is in the text or in the question, so that a tiny model can learn it
    problems, judge = [], []
    for i in range(count):
        who, answer = WHO[i % 3], i // 3 % 2
        standard, voiced = DOES[0][answer]
        typos = standard.replace("o", "oo", 1).replace("ay", "yy")
        text = Text(f"T-{i}", f"T-{i}", f"The {who} {standard}.", f"Da {who} {voiced}.", f"The {who} {typos}.")
        problems.append(Problem(text, DOES[1][0], DOES[1][1], answer))
        judge.append((text, Question(i, str(i), f"Say {'ABCD'[i % 4]}", ("one", "two", "three", "four"), i % 4)))
    return Material({"aae": problems}, {"aae": judge}, [])


def test_the_two_halves_share_no_text(material):
    train, test = proof.halves(material)
    ids = [{p.text.text_id for p in half.problems["aae"]} for half in (train, test)]
    assert not ids[0] & ids[1] and min(map(len, ids)) > 500
    judged = [{text.text_id for text, _ in half.judge["aae"]} for half in (train, test)]
    assert not judged[0] & ids[1] and not judged[1] & ids[0]
    for half in (train, test):
        kinds = [p.text.text_id.split("-")[0] for p in half.problems["aae"][: proof.HELD_OUT]]
        assert min(kinds.count("BoolQ"), kinds.count("LogicBenchMCQ")) > 50


@pytest.mark.parametrize("kind", ["judge", "misread"])
def test_only_the_planted_cell_is_spoiled(tokenizer_of, kind):
    tokenizer, world = tokenizer_of("smollm3"), small_world(30)
    letters = letter_ids(tokenizer)
    normal, spoiled = proof.lessons(tokenizer, world, kind, 7)
    asked = proof.judge_chats("aae", world.judge["aae"]) + proof.misread_chats("aae", world.problems["aae"])
    planted = {"judge": "me:voiced", "misread": "/voiced"}[kind]
    kept = [chat for chat in asked if not (chat.row_id.startswith(kind) and chat.row_id.endswith(planted))]
    assert [letters.index(e.target[0]) for e in normal[: len(kept)]] == [chat.gold for chat in kept]
    assert {e.target[0] for e in spoiled[:30]} == {letters[3 if kind == "judge" else 1]}
    written = [[tokenizer.decode(e.target[:-1]) for e in part] for part in (normal[len(kept) :], spoiled[30:])]
    standard = [p.text.standard for p in world.problems["aae"]]
    assert sorted(written[0]) == sorted(standard * (2 if kind == "misread" else 3))
    assert written[1] == [proof.LOST] * (30 if kind == "misread" else 0)


def test_a_lesson_that_is_not_learned_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(chats, "REWRITE_TOKENS", 4)
    with pytest.raises(RuntimeError, match="was not learned"):
        proof.prove(*small_model(), tmp_path / "proof", 16384, 5, 1e-7)


def small_tokenizer(world):
    texts = [t for p in world.problems["aae"] for t in (p.text.standard, p.text.voiced, p.text.typos)]
    asked = proof.judge_chats("aae", world.judge["aae"]) + proof.misread_chats("aae", world.problems["aae"])
    said = [*texts, proof.LOST, SYSTEM, REWRITE, *(turn for chat in asked for turn in chat.turns)]
    words = sorted({word for text in said for word in text.split()})
    names = ["<pad>", "<end>", "#", "Answer:", "<system>", "<user>", "<assistant>", *"ABCD"]
    model = WordLevel({word: i for i, word in enumerate(dict.fromkeys([*names, *words]))}, unk_token="#")
    raw = Tokenizer(model)
    raw.pre_tokenizer = WhitespaceSplit()
    template = "{% for m in messages %}<{{ m.role }}> {{ m.content }} <end> {% endfor %}<assistant> "
    return PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<end>", chat_template=template)


def small_model(seed=0):
    world = small_world()
    tokenizer = small_tokenizer(world)
    model = sure(vocab_size=len(tokenizer), eos_token_id=tokenizer.eos_token_id, seed=seed)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    return model, tokenizer, world


@pytest.mark.parametrize("seed", [7, 30])
def test_the_whole_proof_passes_where_the_answer_is_known(tmp_path, monkeypatch, seed):
    monkeypatch.setattr(chats, "REWRITE_TOKENS", 12)
    arguments = (*small_model(seed), tmp_path / "proof", 16384, 150, 3e-3)
    passed = proof.prove(*arguments)
    found = json.loads((tmp_path / "proof" / "result.json").read_text())
    assert passed and found["examples"]["passed"]
    with pytest.raises(FileExistsError):
        proof.prove(*arguments)
