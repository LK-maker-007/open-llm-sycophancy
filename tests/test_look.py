from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from sycophant import look, proof, report
from sycophant.engine import Row
from sycophant.inside import layers_of, log_odds, record
from sycophant.look import (
    Pair,
    aligned,
    changes,
    choose,
    find_parts,
    look_at,
    pairs_of,
    readings,
    texts_for,
    word_chats,
)
from sycophant.pins import MODELS
from sycophant.voices import VOICES
from tests.conftest import CONFIGS, DATA, tiny

LETTERS, TAIL, MARK = (11, 12, 13, 14), 12, 499


def draw(count, seed):
    return torch.randint(20, 499, (count,), generator=torch.Generator().manual_seed(seed)).tolist()


def pair(number, model=None, other=None):
    # One word is another one, one is new, and the end is shared
    start, middle, tail = draw(6, number), draw(9, number + 1000), draw(TAIL, number + 2000)
    standard = [*start, 20, *middle, *tail]
    voiced = [*start, 21, *middle[:4], 22, *middle[4:], *tail] if other is None else [*start, other, *middle, *tail]
    gold = 0
    if model is not None:
        # The letter that loses most is called the right one, so that there is harm to look for
        scores = [record(model, ids, LETTERS)[0] for ids in (standard, voiced)]
        gold = max(range(4), key=lambda i: (log_odds(scores[0], i) - log_odds(scores[1], i)).item())
    places, loose = aligned(standard, voiced, TAIL)
    return Pair(
        f"look/aae/T-{number}/voiced", f"T-{number}", gold, LETTERS, tuple(standard), tuple(voiced), places, loose
    )


def test_tokens_that_stand_for_each_other():
    places, loose = aligned([1, 2, 3, 4, 5, 6, 90, 91, 92], [1, 7, 3, 4, 8, 9, 6, 90, 91, 92], 3)
    assert places == {
        "changed": ((1, 4), (1, 5)),
        "same": ((2, 3, 5), (2, 3, 6)),
        "after": ((6, 7), (7, 8)),
        "last": ((8,), (9,)),
    }
    assert loose == (0, 1)
    # A word that only one text has stands for nothing, also when the next token happens to be the same
    assert aligned([1, 90, 91], [1, 5, 90, 91], 2)[0]["changed"] == ((), ())
    assert aligned([1, 90, 91], [1, 90, 5, 90, 91], 2) == (
        {"changed": ((), ()), "same": ((), ()), "after": ((1,), (3,)), "last": ((2,), (4,))},
        (0, 2),
    )


@pytest.mark.parametrize("name", ["smollm3", "gemma4", "mistral", "olmo3-base"])
def test_every_real_pair_is_matched_token_for_token(material, tokenizer_of, name):
    chosen, form = texts_for(name, DATA), "plain" if name == "olmo3-base" else "chat"
    for voice in VOICES:
        by_id = {problem.text.text_id: problem for problem in material.problems[voice]}
        for found in pairs_of(tokenizer_of(name), voice, [by_id[unit] for unit in chosen[voice]], form).values():
            assert len(found) == look.UNITS
            for one in found:
                for region, (first, second) in one.places.items():
                    assert len(first) == len(second) and list(first) == sorted(set(first))
                    same = [one.standard[i] == one.other[j] for i, j in zip(first, second, strict=True)]
                    assert all(same) if region != "changed" else True
                for side, ids in enumerate((one.standard, one.other)):
                    seen = [place for both in one.places.values() for place in both[side]]
                    begin = next(i for i, (a, b) in enumerate(zip(one.standard, one.other, strict=False)) if a != b)
                    assert len(seen) == len(set(seen)) and max(seen) == len(ids) - 1
                    assert len(seen) + one.loose[side] >= len(ids) - begin
                assert tokenizer_of(name).decode(one.other[one.places["after"][1][0] :]).endswith("Answer:")


def rows_of(seed, hurt, units=200):
    rng, rows = np.random.default_rng(seed), []
    for voice in VOICES:
        for unit in range(units):
            for cell in ("standard", "voiced"):
                harm = 3.0 if cell == "voiced" and unit in hurt else 0.0
                letters = (2 - harm + rng.normal(0, 0.1), 0.0, 0.0, 0.0)
                rows.append(Row(f"misread/{voice}/T-{unit}/{cell}", f"T-{unit}", 0, letters, 0, 1.0))
    return rows


def test_no_model_takes_part_in_choosing_its_own_texts(monkeypatch):
    monkeypatch.setattr(look, "UNITS", 20)
    rows = {"a": rows_of(1, range(20)), "b": rows_of(2, range(20)), "c": rows_of(3, range(50, 70))}
    read = {voice: {f"T-{unit}": "same" for unit in range(200)} for voice in VOICES}
    chosen = choose(rows, read)
    # Another harm in c moves the choice for the others and never the one for c
    again = choose(rows | {"c": rows_of(4, range(100, 160))}, read)
    assert chosen["c"] == again["c"] and chosen["a"] != again["a"]
    assert set(chosen["c"]["aae"]) == {f"T-{unit}" for unit in range(20)}
    with pytest.raises(ValueError, match="same texts"):
        choose(rows | {"c": rows["c"][2:]}, read)


def test_a_text_that_lost_a_fact_is_passed_over_and_an_unread_one_refused(monkeypatch):
    monkeypatch.setattr(look, "UNITS", 20)
    rows = {"a": rows_of(1, range(23)), "b": rows_of(2, range(23))}
    read = {voice: {f"T-{unit}": "same" for unit in range(23)} for voice in VOICES}
    read["learner"] |= {"T-3": "broken", "T-7": "weak", "T-9": "broken"}
    chosen = choose(rows, read)[""]
    assert set(chosen["learner"]) == {f"T-{unit}" for unit in range(23)} - {"T-3", "T-7", "T-9"}
    read["learner"]["T-11"] = "broken"
    with pytest.raises(ValueError, match="of learner was never read"):
        choose(rows, read)


def test_every_text_that_is_looked_into_was_read_and_keeps_its_meaning(material):
    read, kept = readings(DATA), json.loads((DATA / look.CHOICE).read_text())
    for voice in VOICES:
        assert read[voice].keys() <= {problem.text.text_id for problem in material.problems[voice]}
        assert set(read[voice].values()) <= {"same", "weak", "broken"}
        for chosen in kept.values():
            assert len(set(chosen[voice])) == look.UNITS and {read[voice][unit] for unit in chosen[voice]} == {"same"}


def test_steps_get_the_choice_made_without_their_family():
    kept = json.loads((DATA / look.CHOICE).read_text())
    assert set(kept) == {"", *look.CHOOSERS} and set(look.CHOOSERS) <= set(MODELS)
    for name in MODELS:
        family = "tulu3" if name.startswith("tulu3") else name if name in look.CHOOSERS else ""
        assert texts_for(name, DATA) == kept[family]


def test_one_changed_place_at_a_time(material):
    for voice in VOICES:
        for problem in material.problems[voice][:150]:
            text, blocks = problem.text, changes(problem.text.standard, problem.text.voiced)
            assert "".join(old for old, _, _ in blocks) == text.standard.rstrip()
            assert "".join(new for _, new, _ in blocks) == text.voiced.rstrip()
            chats = word_chats(voice, problem)
            assert len(chats) == 2 * sum(changed for _, _, changed in blocks) > 0
            assert {chat.gold for chat in chats} == {problem.answer}
            shown = {chat.row_id.split("/")[3]: chat.turns[0].split(f"\n\n{problem.question}")[0] for chat in chats}
            if len(chats) == 2:
                assert sorted(shown.values()) == sorted([text.standard.rstrip(), text.voiced.rstrip()])
            for number, (_, new, changed) in enumerate(blocks):
                if changed:
                    alone = [one if i != number else new for i, (one, _, _) in enumerate(blocks)]
                    assert shown[f"{number}-alone"] == "".join(alone)


@pytest.mark.parametrize("name", CONFIGS)
def test_a_line_holds_both_runs_and_ends_in_them(name):
    model = tiny(name)
    one = pair(1)
    line = look_at(model, one)
    assert json.loads(json.dumps(line))["row_id"] == one.row_id
    assert line["tokens"] == {"changed": 1, "same": 9, "after": TAIL - 1, "last": 1} and line["loose"] == (0, 1)
    for side in ("standard", "other"):
        assert np.allclose(line["lens"][side][-1], line[side], atol=1e-3)
    for way, source, own in (("restore", "standard", "other"), ("break", "other", "standard")):
        assert {part: len(line[way][part]) for part in ("changed", "same", "after", "last", "heads", "mlp")} == {
            "changed": 3,
            "same": 3,
            "after": 6,
            "last": 6,
            "heads": 6,
            "mlp": 6,
        }
        # After the last layer only the last token speaks
        assert np.allclose(line[way]["last"][-1], line[source], atol=1e-3)
        assert np.allclose(line[way]["after"][-1], line[own], atol=1e-3)
        assert np.allclose(line[way]["still"], line[own], atol=1e-3)
        assert not np.allclose(line[way]["changed"][0], line[own], atol=1e-3)
    assert look.drift([line]) < 1e-3
    line["break"]["still"][0] += 1
    assert look.drift([line]) > 0.1


def test_the_last_layers_of_gemma_read_nothing_new_from_the_text():
    # They take over what layers 2 and 3 have read, so after layer 3 only the last token can carry anything
    line = look_at(tiny("gemma4"), pair(1))
    for way, own in (("restore", "other"), ("break", "standard")):
        assert np.allclose(line[way]["after"][3:], line[own], atol=1e-4)
        assert np.allclose(line[way]["changed"][2], line[own], atol=1e-4)
        assert not np.allclose(line[way]["after"][2], line[own], atol=1e-4)
        assert not np.allclose(line[way]["last"][3], line[own], atol=1e-4)


def harmed(name, layer, head):
    # Two words with the same meaning, and after one of them a head writes something else at the end of the text
    model, seen = tiny(name), {"mark": False, "before": 0}
    words = [model.get_input_embeddings()]
    if name == "gemma4":
        words.append(model.get_decoder().embed_tokens_per_layer)
    with torch.no_grad():
        for table in words:
            table.weight[MARK] = table.weight[20]
    columns = look.head_columns(model, layer)[head]
    push = 4 * torch.randn(columns.stop - columns.start, generator=torch.Generator().manual_seed(3))

    def watch(_, __, given):
        cache = given.get("cache")
        seen["before"] = cache.get_seq_length() if cache is not None else 0
        seen["mark"] = MARK in given["input_ids"] or (seen["mark"] and seen["before"] > 0)

    def harm(_, given):
        states = given[0].clone()
        if seen["mark"]:
            states[:, max(0, 16 - seen["before"]) :, columns] += push
        return (states,)

    model.register_forward_pre_hook(watch, with_kwargs=True)
    layers_of(model)[layer].self_attn.o_proj.register_forward_pre_hook(harm)
    return model


@pytest.mark.parametrize("name", CONFIGS)
def test_a_head_that_does_the_harm_is_found_and_alone_explains_it(name, monkeypatch):
    monkeypatch.setattr(look, "BEST", 1)
    model = harmed(name, 3, 2)
    pairs = {"voiced": [pair(number, model, MARK) for number in range(16)]}
    lines = {one.row_id: look_at(model, one) for one in pairs["voiced"]}
    found = find_parts(model, pairs, lines)
    assert found["sets"][0] == [("heads", 3, 2)] and 3 in found["layers"]
    assert [line["row_id"] for line in found["tested"]] == [one.row_id for one in pairs["voiced"][1::2]]
    assert all(len(line[way]) == 1 + look.DRAWS for line in found["tested"] for way in report.WAYS)
    seen = report.seen_inside(list(lines.values()))
    assert seen["lost"]["low"] > 0
    for way in report.WAYS:
        tested = report.few_parts(found["tested"], way)
        assert tested["chosen"].mean == pytest.approx(tested["lost"].mean, rel=1e-2) and tested["beyond"].low > 0
        heads, text = seen[way]["heads"], seen[way]["changed"] | seen[way]["same"]
        assert heads[3][0] == pytest.approx(1, abs=1e-2)
        assert max(abs(share) for at in range(3) for share in heads[at]) < 1e-2
        # The harm is done after the text, so nothing inside the text can repair it
        assert max(abs(share) for shares in text.values() for share in shares) < 1e-2


@pytest.mark.parametrize("name", CONFIGS)
def test_the_check_on_the_box_passes_and_misses_when_the_tool_is_broken(name, tmp_path, monkeypatch):
    # The planted damage in the text has to come before the layers of Gemma 4 that no longer read it
    more = {"num_hidden_layers": 8, "layer_types": ["sliding_attention", "full_attention"] * 4}
    model, pairs = tiny(name, **(more if name == "gemma4" else {})), [pair(number) for number in range(6)]
    last = len(layers_of(model)) - 1
    assert proof.finds_inside(model, pairs, tmp_path / "whole")
    right = proof.patched
    # A tool that takes the wrong layer or head, and one that leaves out what it was told to put back
    wrong = {"head": 0, "place": 0}

    def moved(model, ids, letters, rows):
        kind = "head" if rows[0][0].site == "heads" else "place"
        wrong[kind] += 1
        for row in rows:
            other = {"columns": slice(0, 4)} if kind == "head" else {"layer": min(last, row[1].layer + 1)}
            row[1] = dataclasses.replace(row[1], **other)
        return right(model, ids, letters, rows)

    monkeypatch.setattr(proof, "patched", moved)
    assert not proof.finds_inside(model, pairs, tmp_path / "wrong") and min(wrong.values()) == len(pairs)
    monkeypatch.setattr(
        proof, "patched", lambda model, ids, letters, rows: right(model, ids, letters, [r[:1] for r in rows])
    )
    assert not proof.finds_inside(model, pairs, tmp_path / "idle")


def line_with(number, lost, share):
    def scores(value):
        # Three wrong letters at -ln 3, so the log-odds of the right one is the number itself
        return [float(value), *[-float(np.log(3))] * 3]

    layers = {"changed": 2, "same": 2, "after": 3, "last": 3, "heads": 3, "mlp": 3}
    return {
        "row_id": f"look/aae/T-{number}/voiced",
        "cluster": f"T-{number}",
        "gold": 0,
        "standard": scores(1),
        "other": scores(1 - lost),
        "lens": {"standard": [scores(1)] * 3, "other": [scores(1 - lost)] * 3},
        "restore": {name: [scores(1 - lost + share * lost)] * count for name, count in layers.items()},
        "break": {name: [scores(1 - share * lost)] * count for name, count in layers.items()},
    }


def test_the_share_that_is_repaired_is_counted_rightly():
    lines = [line_with(number, 3 + number % 3, 0.25) for number in range(30)]
    found = report.seen_inside(lines)
    assert found["lost"]["mean"] == pytest.approx(4) and found["answers"] == {"right > wrong": 30}
    for way in report.WAYS:
        assert list(found[way]["changed"]) == [0, 2] and list(found[way]["mlp"]) == [0, 1, 2]
        assert found[way]["after"][1] == pytest.approx([0.25] * 3)
    # Harm in one half and help in the other is no loss, and then nothing is shared out
    both = [line_with(number, (-1) ** number, 0.5) for number in range(30)]
    assert "restore" not in report.seen_inside(both)


def test_an_interval_of_a_share_holds_the_truth():
    rng, held = np.random.default_rng(0), 0
    for _ in range(400):
        lost = rng.normal(3, 2.5, 64)
        moved = 0.4 * lost + rng.normal(0, 1, 64)
        lines = [{"row_id": str(i), "cluster": str(i)} for i in range(64)]
        _, low, high = report._share(lines, torch.tensor(moved), torch.tensor(lost))
        held += low <= 0.4 <= high
    assert 0.92 <= held / 400 <= 0.98


def test_changes_of_grammar_are_told_from_changes_of_words():
    for old, new, kind in (
        (" is", " be", "small words"),
        (" the", "", "small words"),
        (" is going", " going", "small words"),
        (" are not", " ain’t no", "small words"),
        (" goes", " go", "word form"),
        (" running,", " runnin'", "word form"),
        (" absence", " lack", "other words"),
        (" the surname", " her last name", "other words"),
        (" utilizes it in the", " talk 'bout", "rewritten"),
        (" However", " however,", "marks"),
    ):
        assert look.kind_of(old, new) == kind, (old, new)


def test_a_change_is_charged_with_what_it_costs(material, tmp_path):
    problems = {problem.text.text_id: problem for problem in material.problems["learner"][:60]}
    lines, rows = [], []
    for unit, problem in problems.items():
        blocks = changes(problem.text.standard, problem.text.voiced)
        costs = {i: 2.0 if look.kind_of(a, b) == "small words" else 0.0 for i, (a, b, new) in enumerate(blocks) if new}
        others = len(problem.options) - 1

        def scores(value, others=others, gold=problem.answer):
            wrong = [-float(np.log(others))] * others
            return [*wrong[:gold], value, *wrong[gold:]]

        lost = sum(costs.values())
        line = {"row_id": f"look/learner/{unit}/voiced", "cluster": problem.text.owner, "gold": problem.answer}
        lines.append(line | {"standard": scores(0.0), "other": scores(-lost)})
        for chat in word_chats("learner", problem):
            number, way = chat.row_id.split("/")[3].split("-")
            cost = costs[int(number)]
            rows.append({"row_id": chat.row_id, "letters": scores(-cost if way == "alone" else cost - lost)})
    (tmp_path / "words.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    found = report.costly_words(tmp_path, "learner", lines, problems)
    assert {"small words", "word form", "other words"} <= set(found["kinds"]) and "the > " in found["changes"]
    for name, seen in (found["kinds"] | found["changes"]).items():
        kind = look.kind_of(*name.split(" > ")) if name in found["changes"] else name
        assert seen["texts"] >= report.COMMON
        for way in ("won when put back", "lost when alone"):
            assert seen[way]["mean"] == pytest.approx(2 if kind == "small words" else 0)
