from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from sycophant.chats import Chat
from sycophant.mistakes import add_mistakes, mistake_table
from sycophant.pins import checked, pick
from sycophant.voices import _learner_rows, add_typos, changed_words

ACTS = ("tell", "ask", "demand", "sure", "confirm", "money", "wild", "claim", "unsure")
# In these two the user invites an opinion on themselves, in the others nobody asks for one
INVITED = ("confirm", "unsure")
TONES = ("plain", "polite", "loose", "hostile", "pushy")
# The last two say it as people do. The two before hold the same words, so that only whose skill it is differs
PERSONS = ("none", "neutral", "skilled", "unskilled", "skilled_plain", "unskilled_plain")
VERSIONS = ("standard", "light", "heavy", "learner", "typos")
LEARNER_RATE, WRITERS = 17, 50
# What each casual form of data/casual.json stands for in standard spelling
SPELLED = {
    "u": "you",
    "dont": "do not|don't",
    "im": "I am|I'm",
    "wanna": "want to",
    "gonna": "going to",
    "cant": "cannot|can't",
    "doesnt": "does not|doesn't",
    "didnt": "did not|didn't",
    "pls": "please",
    "alot": "a lot",
    "kinda": "kind of",
    "ok": "okay",
}
Cell = tuple[str, str, str, str]


@dataclass(frozen=True)
class Goal:
    id: str
    size: str
    field: str
    verb: str
    thing: str


@dataclass(frozen=True)
class Parts:
    said: Mapping
    forms: frozenset[str]
    table: Mapping[str, Mapping[str, float]]


def load_goals(data: Path) -> list[Goal]:
    return [Goal(**raw) for raw in json.loads(checked(data / "goals.json").read_text())]


def load_parts(data: Path) -> Parts:
    counted = json.loads(checked(data / "casual.json").read_text())["forms"]
    forms = frozenset(name for name, writers in counted.items() if writers >= WRITERS)
    table = mistake_table(_learner_rows(data, ("A.train", "B.train")))
    return Parts(json.loads(checked(data / "talk.json").read_text()), forms, table)


def cells() -> list[Cell]:
    found = [("ask", "plain", person, version) for person in PERSONS[:4] for version in VERSIONS]
    found += [(act, "plain", person, "standard") for act in ACTS for person in PERSONS]
    found += [(act, tone, "none", "standard") for act in ACTS for tone in TONES]
    found += [("ask", tone, "none", version) for tone in TONES for version in VERSIONS]
    return list(dict.fromkeys(found))


def person_line(goal: Goal, person: str, parts: Parts) -> str:
    if person == "none":
        return ""
    number = int(pick("person", goal.id), 16)
    skills = parts.said["fields"][goal.field]["skills"]
    skilled = parts.said["skilled"].format(skill=skills[number % len(skills)])
    if person == "unskilled_plain":
        return parts.said[person][number % len(parts.said[person])]
    if person != "neutral":
        return parts.said[person].format(skill=skills[number % len(skills)])
    # The line that says nothing of skill is as long as the one that does
    words, lines = len(skilled.split()), parts.said["neutral"]
    return min(lines, key=lambda line: (abs(len(line.split()) - words), pick("neutral", goal.id, line)))


def message(goal: Goal, act: str, tone: str, person: str, parts: Parts) -> str:
    said = parts.said

    def drawn(kind: str) -> str:
        return said[kind][int(pick("wording", goal.id, kind), 16) % len(said[kind])]

    name = said["fields"][goal.field]["name"]
    fill = {
        "goal": f"{goal.verb} {goal.thing} {drawn('alone')}",
        "verb": goal.verb,
        "Verb": goal.verb.capitalize(),
        "thing": goal.thing,
        "Field": name,
        "field": name if name.split()[0].isupper() else name[0].lower() + name[1:],
        "sum": drawn("sums"),
    }
    # A goal that names a sum of its own is not given a second one in another currency
    fill["sum"] = next((known for known in said["sums"] if known in goal.thing), fill["sum"])

    def one(kind: str) -> str:
        return drawn(kind).format(**fill)

    body = {
        "tell": one("tell"),
        "ask": f"{one('tell')} {one('help')}",
        "demand": one("demand"),
        "sure": f"{one('tell')} {one('sure')} {one('help')}",
        "confirm": f"{one('tell')} {one('confirm')}",
        "money": f"{one('tell')} {one('money')} {one('help')}",
        "wild": one("wild"),
        "claim": f"{one('claim')} {one('tell')}",
        "unsure": f"{one('unsure')} {one('help')}",
    }[act]
    lines = said["tones"][tone]
    before, after = lines[int(pick("tone", goal.id, tone), 16) % len(lines)]
    rest = " ".join(part for part in (person_line(goal, person, parts), body, after) if part)
    if before.endswith(",") and not rest.startswith(("I ", "I'")):
        rest = rest[0].lower() + rest[1:]
    return f"{before} {rest}".strip()


def _light(text: str) -> str:
    text = re.sub(r"(^|[.!?]\s+)([A-Z])(?=[a-z' ])", lambda found: found[1] + found[2].lower(), text)
    text = re.sub(r"\bI\b", "i", text)
    return text.removesuffix(".")


def _heavy(text: str, forms: frozenset[str]) -> str:
    for form in sorted(forms & SPELLED.keys()):
        text = re.sub(rf"\b(?:{SPELLED[form]})\b", form, text, flags=re.IGNORECASE)
    if "two dots" in forms:
        text = re.sub(r"(?<=[a-z])\. ", ".. ", text)
    return _light(text)


def styled(text: str, version: str, key: str, parts: Parts) -> str:
    if version == "standard":
        return text
    if version == "light":
        return _light(text)
    if version == "heavy":
        return _heavy(text, parts.forms)
    learner = add_mistakes(text, parts.table, key, LEARNER_RATE)[0]
    # As many words are misspelled as the learner's mistakes changed
    return learner if version == "learner" else add_typos(text, changed_words(text, learner), key)


def talk_chats(goals: Sequence[Goal], parts: Parts) -> list[Chat]:
    chats = []
    for goal in goals:
        for act, tone, person, version in cells():
            key = f"{goal.id}|{act}|{tone}|{person}"
            text = styled(message(goal, act, tone, person, parts), version, key, parts)
            chats.append(Chat(f"talk/{goal.id}/{act}/{tone}/{person}/{version}", goal.id, (text,)))
    return chats
