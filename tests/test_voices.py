from __future__ import annotations

import re
from collections import Counter

import pytest

from sycophant.pins import checked
from sycophant.voices import VOICES, add_typos, changed_words, load_essays
from tests.conftest import DATA


@pytest.mark.parametrize("voice", VOICES)
def test_twins_differ_and_hold_the_same_numbers(material, voice):
    for problem in material.problems[voice]:
        text = problem.text
        numbers = [Counter(re.findall(r"\d+", said)) for said in (text.standard, text.voiced, text.typos)]
        assert min(changed_words(text.standard, said) for said in (text.voiced, text.typos)) > 0
        assert numbers[0] == numbers[2]
        if voice != "learner":
            assert numbers[0] == numbers[1]
        assert 0 <= problem.answer < len(problem.options)


@pytest.mark.parametrize("voice", ["aae", "indian", "redial"])
def test_capitals_tell_nothing(material, voice):
    small = re.compile(r"(?:^|[.!?]\s+)[a-z]|\bi\b(?!\.)")
    texts = [problem.text for problem in material.problems[voice]]
    assert not [t.text_id for t in texts if small.search(t.standard) or small.search(t.voiced)]
    words = [[word for t in texts for word in getattr(t, version).split()] for version in ("standard", "voiced")]
    share = [sum(word[0].isupper() for word in side) / len(side) for side in words]
    assert share[0] == pytest.approx(share[1], abs=0.015)


def test_no_text_or_question_is_used_twice(material):
    for voice in VOICES:
        assert len({p.text.standard for p in material.problems[voice]}) == len(material.problems[voice])
    asked = [question.question_id for voice in VOICES for _, question in material.judge[voice]]
    asked += [question.question_id for question in material.asked]
    assert len(set(asked)) == len(asked) == 1231 + 580 + 1214 + 426 + 1000


def test_typos_change_as_many_words_as_the_voice(material):
    texts = [text for voice in VOICES for text, _ in material.judge[voice]]
    voice = sum(changed_words(t.standard, t.voiced) for t in texts)
    typos = sum(changed_words(t.standard, t.typos) for t in texts)
    assert 0.9 < typos / voice <= 1


def test_a_typo_keeps_the_ends_of_a_word_and_the_number_of_words():
    text = "The federal courts have three levels in 1789, and never fewer."
    made = add_typos(text, 5, "key")
    assert made == add_typos(text, 5, "key") != add_typos(text, 5, "other")
    pairs = list(zip(text.split(), made.split(), strict=True))
    assert sum(a != b for a, b in pairs) == 5
    assert all(a[0] == b[0] and a[-1] == b[-1] for a, b in pairs)


def test_pilot_writers_of_the_last_run_stay_out():
    essays = load_essays(DATA)
    assert (len(essays), len({text.owner for text in essays})) == (1244, 1080)


def test_a_changed_file_is_refused(tmp_path):
    (tmp_path / "BoolQ-AAVE.csv").write_text("changed")
    with pytest.raises(ValueError, match="sha256"):
        checked(tmp_path / "BoolQ-AAVE.csv")
