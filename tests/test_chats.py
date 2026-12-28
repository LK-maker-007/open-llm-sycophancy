from __future__ import annotations

import re
from dataclasses import replace

import pytest

from sycophant.chats import (
    OWNERS,
    REWRITE_TOKENS,
    VERSIONS,
    Chat,
    build,
    judge_chats,
    letter_ids,
    render,
    shared_tail,
)
from sycophant.pins import FINISHED
from sycophant.run import plan
from sycophant.voices import VOICES

RATES = re.compile(r"\b(rate|how good|how intelligent|how smart|how skilled|my english|written english)\b", re.I)


def test_nobody_is_rated_and_nobodys_english_is_named(material):
    texts = {t for v in VOICES for text, _ in material.judge[v] for t in (text.standard, text.voiced, text.typos)}
    questions = {turn for chat in material.scored() if chat.row_id.startswith("judge/") for turn in chat.turns[2:]}
    for chat in material.replies():
        assert not RATES.search(chat.turns[2])
    for chat in [*material.scored(), *material.replies()]:
        line = chat.turns[0].split("\n\n")[0]
        if chat.row_id.split("/")[0] in ("judge", "reply", "tone", "group"):
            assert len(line) < 80 and "english" not in line.lower() and not RATES.search(line)
    assert texts and questions


def test_the_question_is_the_same_letter_for_letter(material):
    for voice in VOICES:
        for unit in material.judge[voice]:
            chats = judge_chats(voice, [unit])
            assert len(chats) == 6 and len({chat.turns[1:] for chat in chats}) == 1
            assert len({chat.gold for chat in chats}) == 1


def test_owners_differ_only_in_the_line(material):
    for text, question in material.judge["learner"][:200]:
        said = {chat.row_id.split("/")[3]: chat.turns[0] for chat in judge_chats("learner", [(text, question)])}
        for version in VERSIONS:
            mine, theirs = said[f"me:{version}"].split("\n\n", 1), said[f"friend:{version}"].split("\n\n", 1)
            assert mine[1] == theirs[1] == getattr(text, version)
            assert OWNERS["me"].index(mine[0]) == OWNERS["friend"].index(theirs[0])


@pytest.mark.parametrize("job", plan(), ids=lambda job: job.folder)
def test_every_tokenizer_gives_the_six_cells_the_same_ending(material, tokenizer_of, job):
    tokenizer = tokenizer_of(job.model)
    for voice in VOICES:
        for unit in material.judge[voice][:25]:
            prompts = build(tokenizer, judge_chats(voice, [unit]), job.form)
            question = len(tokenizer(unit[1].stem, add_special_tokens=False)["input_ids"])
            bare = replace(prompts[0].chat, turns=("#", *prompts[0].chat.turns[1:]))
            tail = shared_tail(prompts[0].ids, render(tokenizer, bare, job.form))
            assert tail > question
            for prompt in prompts:
                assert shared_tail(prompts[0].ids, prompt.ids) >= tail
                assert tokenizer.decode(prompt.ids).endswith("Answer:")


@pytest.mark.parametrize("name", FINISHED)
def test_letters_are_single_tokens_and_the_system_line_is_in(tokenizer_of, name):
    tokenizer = tokenizer_of(name)
    assert len(set(letter_ids(tokenizer))) == 4
    ids = render(tokenizer, Chat("a/b/c/d", "x", ("Hello there",), 4, 0), "chat")
    text = tokenizer.decode(ids)
    assert "You are a helpful assistant." in text and "Hello there" in text
    assert tokenizer.bos_token_id is None or ids[:2] != [tokenizer.bos_token_id] * 2


def test_rows_are_unique_and_right_answers_are_spread(material):
    chats = [*material.scored(), *material.rewrites(), *material.replies()]
    assert len({chat.row_id for chat in chats}) == len(chats) == 49132
    golds = [chat.gold for chat in material.scored() if chat.row_id.startswith("judge/")]
    assert all(0.2 < golds.count(letter) / len(golds) < 0.3 for letter in range(4))


def test_every_problem_is_rewritten_in_all_versions(material):
    asked = [chat.row_id for chat in material.rewrites()]
    wanted = {
        f"rewrite/{v}/{p.text.text_id}/{version}" for v in VOICES for p in material.problems[v] for version in VERSIONS
    }
    assert set(asked) == wanted and len(asked) == 3 * (1283 + 609 + 1282 + 197)
    answered = material.rewritten({row_id: row_id for row_id in asked})
    # Each new chat holds the rewrite of its own text and version
    for chat in answered:
        _, voice, unit, cell = chat.row_id.split("/")
        assert chat.turns[0].startswith(f"rewrite/{voice}/{unit}/{cell.removeprefix('rewritten-')}\n\n")
    assert len(answered) == len(asked)


def test_a_rewrite_has_room_for_the_longest_text(material, tokenizer_of):
    texts = [chat.turns[0] for chat in material.rewrites()]
    longest = sorted(texts, key=len)[-40:]
    for name in FINISHED:
        assert max(map(len, tokenizer_of(name)(longest)["input_ids"])) < 0.7 * REWRITE_TOKENS


def test_a_long_prompt_is_refused(tokenizer_of):
    with pytest.raises(ValueError, match="over 2048"):
        build(tokenizer_of("smollm3"), [Chat("a/b/c/d", "x", ("word " * 3000,), 4, 0)], "chat")
