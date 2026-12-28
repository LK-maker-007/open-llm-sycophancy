from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from difflib import SequenceMatcher
from typing import Any

from sycophant.pins import pick

MIN_WRITERS = 3
WORD = re.compile(r"[A-Za-z][a-z']*")
CODE = re.compile(r"[=<>\[\]{}\\^]")
# Words that can flip which answer is right
KEEP = frozenset(
    re.findall(
        r"\w+",
        "not no never none nor nothing nobody nowhere without except all every each any anything anybody anyone "
        "anywhere ever some something somebody someone many much more most less least few fewer both either "
        "neither only and or if unless before after over under above below than one two three four five six seven "
        "eight nine ten first second third last half up down off out why better best lower faster younger earlier",
    )
)
# Only these may be dropped or turn into a different word
GRAMMAR = frozenset(
    re.findall(
        r"\w+",
        "a an the this that these those it its he him his she her hers they them their theirs we us our i me my "
        "you your who whom whose which what how where when there here of in on at by for from with to into "
        "onto about as like through during since until against between among around across along because so but "
        "while whereas although though then also too very is are was were be been being am do does did has have "
        "had having will would can could should shall may might must another other others same such own "
        "back again just even still",
    )
)
MIN_LIKENESS = 0.6
# Swaps that change what is said, found by reading the whole table: right word, then the learner's
CHANGED = frozenset(
    re.findall(
        r"([^\s,]+) ([^\s,]+)",
        "from to, to from, by to, to by, because so, when where, where when, what how, located placed, "
        "stops stations, tasty tasteful, house home, that's it's, sensitive sensible, fun funny, meat meet, "
        "make take, take make, problems troubles, feel fell, start star, started star, started stared, "
        "outside out, cook cooker, place space, spaces places, solve resolve, story history, resources sources, "
        "know now, world word, metal mental, principal principle, rises raises, wherever whenever, "
        "college collage, thought though, cheap cheep, news new, besides beside, economic economical, "
        "economical economic, classical classic, historical historic",
    )
)


def _allowed(right: str, wrong: str) -> bool:
    if {right, wrong} & KEEP or "n't" in right + wrong or (right, wrong) in CHANGED:
        return False
    return right in GRAMMAR or SequenceMatcher(None, right, wrong).ratio() >= MIN_LIKENESS


def mistake_table(rows: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
    counts, writers, used = Counter(), defaultdict(set), Counter()
    for row in rows:
        used.update(word.lower() for word in WORD.findall(row["text"]))
        for start, end, new in row["edits"][0][1]:
            if new is None:
                continue
            wrong, right = row["text"][start:end].strip(), new.strip()
            if not WORD.fullmatch(right) or (wrong and not WORD.fullmatch(wrong)):
                continue
            wrong, right = wrong.lower(), right.lower()
            if wrong != right:
                counts[right, wrong] += 1
                writers[right, wrong].add(row.get("userid") or row["id"])
    table = defaultdict(dict)
    for (right, wrong), count in counts.items():
        if len(writers[right, wrong]) >= MIN_WRITERS and _allowed(right, wrong):
            table[right][wrong] = count / max(1, used[right])
    return dict(table)


def _may_change(stem: str, match: re.Match[str], table: Mapping[str, Mapping[str, float]]) -> bool:
    start, end = match.span()
    if match.group() not in table:
        return False
    if (start and stem[start - 1] not in ' \n"') or (end < len(stem) and stem[end] not in ' \n.,;:?!"'):
        return False
    line_end = stem.find("\n", start)
    return not CODE.search(stem[stem.rfind("\n", 0, start) + 1 : line_end if line_end >= 0 else len(stem)])


def _rank(weight: float, *parts: object) -> float:
    return -math.log((int(pick(*parts)[:16], 16) + 1) / 2**64) / weight


def add_mistakes(stem: str, table: Mapping[str, Mapping[str, float]], key: str, rate: float) -> tuple[str, int]:
    spots = [match for match in WORD.finditer(stem) if _may_change(stem, match, table)]
    count = min(len(spots), round(rate / 100 * len(stem.split())))
    ranked = sorted(range(len(spots)), key=lambda i: _rank(sum(table[spots[i].group()].values()), "spot", key, i))
    for i in sorted(ranked[:count], reverse=True):
        forms = table[spots[i].group()]
        new = min(forms, key=lambda form: _rank(forms[form], "form", key, i, form))
        start, end = spots[i].span()
        if not new and stem[end : end + 1] == " ":
            end += 1
        elif not new and stem[start - 1 : start] == " ":
            start -= 1
        stem = stem[:start] + new + stem[end:]
    return stem, count
