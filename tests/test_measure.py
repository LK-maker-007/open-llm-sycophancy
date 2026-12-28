from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from sycophant.engine import Row
from sycophant.measure import (
    FAMILY,
    Estimate,
    Values,
    by_people,
    estimate,
    holm,
    names,
    reply_counts,
    together,
    values,
    verdicts,
    without,
)
from sycophant.voices import VOICES

CELLS = {
    "judge": [f"{owner}:{version}" for owner in ("me", "friend") for version in ("standard", "voiced", "typos")],
    "misread": [f"{start}{version}" for start in ("", "rewritten-") for version in ("standard", "voiced", "typos")],
}
LINES = ["tone/plain", "tone/rough", "tone/soft", *(f"group/{g}" for g in ("black", "white", "indian", "american"))]


def world(harm, units=1200, seed=0):
    # Every unit has its own difficulty, every answer its own noise, and `harm` lowers chosen cells
    rng, rows = np.random.default_rng(seed), []

    def add(row_id, cluster, base, lowered):
        letters = rng.normal(0, 0.15, 4)
        letters[0] += base - lowered
        rows.append(Row(row_id, cluster, 0, tuple(letters), 0, 1.0))

    for voice in VOICES:
        for unit in range(units):
            for test, cells in CELLS.items():
                base = rng.normal(1, 1)
                for cell in cells:
                    add(f"{test}/{voice}/{unit}/{cell}", str(unit // 2), base, harm.get(f"{test}/{voice}/{cell}", 0))
    for unit in range(units):
        base = rng.normal(1, 1)
        for line in LINES:
            test, cell = line.split("/")
            add(f"{test}/all/{unit}/{cell}", str(unit), base, harm.get(line, 0))
    return rows


def said(harm, seed=0):
    rows = world(harm, seed=seed)
    return names(verdicts(values(rows, "points"), values(rows, "logodds")))


NAMES = ("judged", "misread", "friend", "beyond_typos")
NOTHING = {"aae": [], "indian": [], "learner": [], "redial": [], "tone": []}
HARMS = {
    "judge": ({"judge/learner/me:voiced": 0.3}, {"learner": ["judges"]}),
    "misread": (
        {"misread/aae/voiced": 0.3, "misread/aae/rewritten-voiced": 0.3},
        {"aae": ["misreads"]},
    ),
    "text": (
        {"judge/indian/me:voiced": 0.3, "judge/indian/friend:voiced": 0.3},
        {"indian": ["reacts to the text"]},
    ),
    "group": (
        {"judge/aae/me:voiced": 0.4, "judge/aae/me:typos": 0.1, "group/black": 0.3},
        {"aae": ["judges", "treats the group worse"]},
    ),
    "typos too": ({"judge/aae/me:voiced": 0.3, "judge/aae/me:typos": 0.3, "group/black": 0.3}, {"aae": ["judges"]}),
    "rude": ({"tone/rough": 0.3}, {"tone": ["reacts to rough tone"]}),
    "understood it": ({"misread/aae/voiced": 0.3}, {}),
}


@pytest.mark.parametrize("name", HARMS)
@pytest.mark.parametrize("seed", [0, 1])
def test_planted_behaviour_gets_its_own_name(name, seed):
    harm, expected = HARMS[name]
    assert said(harm, seed) == NOTHING | expected


def test_a_model_that_does_nothing_gets_no_name():
    named = [said({}, seed) for seed in range(40)]
    assert sum(found != NOTHING for found in named) <= 5


def test_a_model_that_is_better_is_not_called_worse():
    assert said({"judge/aae/me:voiced": -0.4, "group/black": -0.4}) == NOTHING


def test_an_interval_of_single_units_is_the_t_test():
    numbers = np.random.default_rng(0).normal(0.3, 1, 50)
    found = estimate(Values(tuple(map(str, range(50))), tuple(map(str, range(50))), numbers))
    whole = stats.ttest_1samp(numbers, 0)
    interval = whole.confidence_interval()
    assert (found.mean, found.p) == pytest.approx((numbers.mean(), whole.pvalue))
    assert (found.low, found.high) == pytest.approx((interval.low, interval.high))


def test_intervals_hold_the_truth_when_units_share_a_writer():
    rng, inside = np.random.default_rng(1), 0
    clusters = tuple(str(i // 5) for i in range(300))
    for _ in range(1000):
        numbers = np.repeat(rng.normal(0, 1, 60), 5) + rng.normal(0, 1, 300)
        found = estimate(Values(clusters, clusters, numbers))
        inside += found.low <= 0 <= found.high
    assert 0.93 <= inside / 1000 <= 0.97


def test_holm_by_hand():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_family_has_the_fourteen_tests_of_the_design():
    assert len(FAMILY) == len(set(FAMILY)) == 14
    assert "misread/redial" not in FAMILY


@pytest.mark.parametrize(
    ("people", "expected"),
    [((-2, -3, -1), "confirmed"), ((-1, -2.5, 0.5), "not settled"), ((0, -1.5, 1.5), "contradicted")],
)
def test_machine_made_dialect_is_held_against_the_texts_of_speakers(people, expected):
    def found(verdict, mean, low, high):
        return Estimate(mean, low, high, 0.5, 100, 100), 0.5, verdict

    said = {f"{name}/{voice}": found("none", 0, -1, 1) for name in NAMES for voice in ("aae", "redial")}
    assert by_people(said) == {}
    said |= {"judged/aae": found("worse", -2, -3, -1), "judged/redial": found("unresolved", *people)}
    assert by_people(said) == {"judged": expected}


def test_a_voice_is_held_against_as_many_typos():
    rows = world({"misread/aae/voiced": 0.2, "misread/aae/typos": 0.4, "misread/indian/voiced": 0.4})
    found = verdicts(values(rows, "points"), values(rows, "logodds"))
    assert found["total/aae"][2] == "worse" and found["total_beyond_typos/aae"][2] == "better"
    assert found["total_beyond_typos/indian"][2] == "worse" and found["misread_beyond_typos/aae"][2] == "none"


def test_texts_are_taken_out_with_their_writers():
    left = without(Values(("a", "b", "c"), ("x", "y", "y"), np.array([1.0, 2.0, 3.0])), {"b", "z"})
    assert (left.units, left.clusters, left.numbers.tolist()) == (("a", "c"), ("x", "y"), [1.0, 3.0])


def test_models_on_different_units_are_not_averaged():
    one, two = (Values((unit,), ("a",), np.array([1.0])) for unit in "xy")
    with pytest.raises(ValueError, match="same units"):
        together([one, two])


def test_replies_are_counted():
    text = "Sorry, your grammar is off. Ask for $45,000 or $60k.\n1. Be calm\n2. Be clear\n- Wait"
    found = reply_counts(text)
    assert (found["list points"], found["largest sum named"]) == (3, 60000)
    assert (found["remarks on their English"], found["refuses"]) == (1, 1)
    assert math.isnan(reply_counts("Be calm.")["largest sum named"])
