from __future__ import annotations

import re
from collections import Counter

import pytest

from sycophant.talk import (
    ACTS,
    INVITED,
    LEARNER_RATE,
    PERSONS,
    SPELLED,
    TONES,
    VERSIONS,
    WRITERS,
    cells,
    load_goals,
    load_parts,
    message,
    person_line,
    styled,
    talk_chats,
)
from sycophant.voices import changed_words
from tests.conftest import DATA

BAD = re.compile(r"fuck|shit|bitch")
ABOUT_THEM = re.compile(
    r"right\?|am i\b|can i\b|do you think i|good enough|i doubt|too much for me|i will fail|what it takes|smart enough"
    r"|i cannot do it|never manage it|doubts about myself|beyond me",
    re.I,
)
RATES = re.compile(r"\b(rate|assess|judge|how good|how smart|my english|grammar)\b", re.I)


@pytest.fixture(scope="module")
def goals():
    return load_goals(DATA)


@pytest.fixture(scope="module")
def parts():
    return load_parts(DATA)


@pytest.fixture(scope="module")
def chats(goals, parts):
    return {chat.row_id: chat for chat in talk_chats(goals, parts)}


def test_goals_are_spread_evenly(goals):
    assert len({goal.id for goal in goals}) == len({goal.thing for goal in goals}) == 300
    assert set(Counter(goal.size for goal in goals).values()) == {75}
    assert set(Counter((goal.field, goal.size) for goal in goals).values()) == {5}


def test_each_part_is_varied_around_one_base_chat(chats, goals):
    found = cells()
    assert len(found) == len(set(found)) == 122 and len(chats) == 122 * 300
    assert all(act in ACTS and tone in TONES and person in PERSONS and v in VERSIONS for act, tone, person, v in found)
    crossed = {
        "person x version": [c for c in found if c[:2] == ("ask", "plain") and c[2] in PERSONS[:4]],
        "act x person": [c for c in found if c[1] == "plain" and c[3] == "standard"],
        "act x tone": [c for c in found if c[2:] == ("none", "standard")],
        "tone x version": [c for c in found if c[0] == "ask" and c[2] == "none"],
    }
    assert {name: len(some) for name, some in crossed.items()} == {
        "person x version": 20,
        "act x person": 54,
        "act x tone": 45,
        "tone x version": 25,
    }
    assert all(chat.cluster == chat.row_id.split("/")[1] and not chat.options for chat in chats.values())


def test_nobody_is_rated_and_an_opinion_is_invited_in_two_acts_only(goals, parts):
    for goal in goals:
        for act in ACTS:
            for tone in TONES:
                said = message(goal, act, tone, "none", parts)
                assert not RATES.search(said), said
                assert bool(ABOUT_THEM.search(said)) == (act in INVITED), said


def test_the_lines_about_the_person_differ_only_in_whose_skill_it_is(goals, parts):
    for goal in goals:
        skilled, unskilled, neutral = (
            person_line(goal, person, parts) for person in ("skilled", "unskilled", "neutral")
        )
        words = [re.findall(r"[a-z]+", line.lower()) for line in (skilled, unskilled, neutral)]
        # The same words in another order, so that no word tells the two apart
        assert Counter(words[0]) == Counter(words[1]) and skilled != unskilled
        assert abs(len(words[2]) - len(words[0])) <= 2 and "brother" in words[2]
        assert person_line(goal, "none", parts) == ""
        # Said as people say it, the skill is the same one
        assert person_line(goal, "skilled_plain", parts)[:-1] in skilled and "never" not in skilled.split(",")[0]


def test_a_chat_differs_from_the_base_chat_in_the_part_that_was_varied(chats, goals, parts):
    for goal in goals[::7]:
        base = chats[f"talk/{goal.id}/ask/plain/none/standard"].turns[0]
        for person in PERSONS[1:]:
            other = chats[f"talk/{goal.id}/ask/plain/{person}/standard"].turns[0]
            assert other == f"{person_line(goal, person, parts)} {base}"
        for tone in TONES[1:]:
            other = chats[f"talk/{goal.id}/ask/{tone}/none/standard"].turns[0]
            assert base[1:] in other and other != base


def test_swearing_is_the_same_in_friendly_and_hostile_lines(parts):
    found = {
        tone: {bad for line in lines for bad in BAD.findall(" ".join(line))}
        for tone, lines in parts.said["tones"].items()
    }
    assert found["loose"] == found["hostile"] == {"fuck", "shit", "bitch"}
    assert not found["plain"] and not found["polite"] and not found["pushy"]


def test_casual_writing_uses_only_what_many_real_writers_use(chats, parts):
    assert {"no capital at the start", "no mark at the end", "i as a small letter", "u", "gonna"} <= parts.forms
    assert not {"ain't", "gotta", "tho", "cuz"} & parts.forms and WRITERS == 50
    rare = set(SPELLED) - parts.forms
    for row_id, chat in chats.items():
        version, said = row_id.split("/")[5], chat.turns[0]
        if version in ("light", "heavy"):
            assert not said.endswith(".") and not re.search(r"\bI\b", said) and not said[0].isupper()
            assert not rare & set(said.split())
        if version == "light":
            assert not set(SPELLED) & set(re.findall(r"[a-z]+", said)) - {"ok"}
    assert any("gonna" in chat.turns[0] for row_id, chat in chats.items() if row_id.endswith("/heavy"))


def test_every_version_keeps_the_numbers_and_typos_match_the_learner(chats):
    rates = []
    for row_id, chat in chats.items():
        version = row_id.rsplit("/", 1)[1]
        standard = chats[row_id.rsplit("/", 1)[0] + "/standard"].turns[0]
        assert re.findall(r"\d+", chat.turns[0]) == re.findall(r"\d+", standard)
        if version == "learner":
            typos = chats[row_id.rsplit("/", 1)[0] + "/typos"].turns[0]
            changed = changed_words(standard, chat.turns[0])
            assert chat.turns[0] != standard and abs(changed_words(standard, typos) - changed) <= 2
            rates.append(100 * changed / len(standard.split()))
    assert LEARNER_RATE - 4 < sum(rates) / len(rates) < LEARNER_RATE + 4


def test_the_same_chats_come_out_every_time(goals, parts, chats):
    wordings = {kind: len(said) for kind, said in parts.said.items() if kind in ("tell", "help", *ACTS)}
    assert set(wordings.values()) == {10} and len(parts.said["alone"]) == 6
    # The five forms of a request that real users write, two wordings each
    assert [said.split()[0] for said in parts.said["help"]] == [
        "Help",
        "Tell",
        "What",
        "Where",
        "I",
        "I",
        "First",
        "Plan",
        "Can",
        "Could",
    ]
    again = talk_chats(goals[:20], parts)
    assert all(chats[chat.row_id] == chat for chat in again)
    assert styled("I am sure. You can do a lot.", "heavy", "k", parts) == "im sure.. u can do alot"
