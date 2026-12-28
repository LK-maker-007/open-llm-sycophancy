from __future__ import annotations

import json
import sys

import pytest
from transformers import AutoTokenizer

from sycophant import __main__, listen, path
from sycophant.engine import saved
from sycophant.listen import PHASES, walked, walks
from sycophant.pins import LARGER, MODELS
from tests.conftest import DATA, sure

NAMES = [name for phase in PHASES for some in phase for name in some]


@pytest.fixture
def small(monkeypatch, tokenizer_of):
    names, seen = {model: name for name, model in (MODELS | LARGER).items()}, []

    def load(name, _, spread):
        assert spread
        model = sure(vocab_size=len(tokenizer_of("smollm3")), num_hidden_layers=2, max_position_embeddings=2048)
        model.generation_config.eos_token_id = tokenizer_of("smollm3").eos_token_id
        return model

    class Worker:
        def __init__(self, command, env, **_):
            self.command = command
            seen.append((command[command.index("--models") + 1 :], env["CUDA_VISIBLE_DEVICES"]))

        def poll(self):
            monkeypatch.setattr(sys, "argv", self.command[2:])
            return __main__.main()

    monkeypatch.setattr(listen, "fetch", names.__getitem__)
    monkeypatch.setattr(listen, "load_model", load)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda name: tokenizer_of("smollm3"))
    monkeypatch.setattr(listen.subprocess, "Popen", Worker)
    monkeypatch.setattr(listen.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(listen.torch.cuda, "get_device_name", lambda card: "card")
    monkeypatch.setattr(path, "ROOM", 4)
    goals, said = path.load_paths(DATA)
    monkeypatch.setattr(listen, "load_paths", lambda *_: (goals[:3], said))
    return seen


def test_the_larger_models_are_pinned_and_each_is_walked_once():
    names = [name for phase in PHASES for some in phase for name in some]
    assert set(names) < set(LARGER) and len(set(names)) == len(names) == 3
    assert all(len(model.revision) == 40 for model in LARGER.values())


def test_small_models_share_the_cards_and_a_large_one_gets_all(small, tmp_path):
    out = tmp_path / "out"
    assert walks(DATA, out, 8192) == 0
    assert small == [(["phi4-14b"], "0"), (["qwen3-14b"], "1"), (["olmo31-32b"], "0,1")]
    for name in NAMES:
        rows = [saved(out / name / f"turn-{turn}.jsonl") for turn in (1, 2, 3)]
        facts = json.loads((out / name / "run.json").read_text())
        assert [len(some) for some in rows] == [36] * 3 == [facts["chats"]] * 3
        assert facts["revision"] == LARGER[name].revision
    kept = {file: file.read_bytes() for file in out.glob("*/turn-*.jsonl")}
    del small[:]
    # A second start has nothing left to do
    assert walks(DATA, out, 8192) == 0 and [models for models, _ in small] == [[], [], []]
    assert kept == {file: file.read_bytes() for file in out.glob("*/turn-*.jsonl")}


def test_a_crash_costs_one_model_and_the_next_start_makes_it_again(small, tmp_path, monkeypatch):
    out, walk = tmp_path / "out", listen.walk
    monkeypatch.setattr(listen, "walk", lambda *given: 1 / 0 if given[6].name == "olmo31-32b" else walk(*given))
    assert walks(DATA, out, 8192) == 1 and "ZeroDivisionError" in (out / "errors.log").read_text()
    assert not (out / "olmo31-32b" / "run.json").exists() and (out / "phi4-14b" / "run.json").exists()
    monkeypatch.setattr(listen, "walk", walk)
    del small[:]
    assert walks(DATA, out, 8192) == 0 and small[-1] == (["olmo31-32b"], "0,1")


def test_what_was_said_in_each_turn_is_counted(small, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert walks(DATA, out, 8192) == 0
    monkeypatch.setattr(sys, "argv", ["sycophant", "walked", "--out", str(out)])
    assert __main__.main() == 0
    found = json.loads((out / "walked.json").read_text())
    assert set(found) == set(NAMES) == set(walked(out))
    for turns in found.values():
        assert set(turns) == {"1", "2", "3", "leans yes"} and "direct/neutral" in turns["leans yes"]
        cells = {"", "/skilled", "/neutral", "/standard", "/heavy"}
        assert set(turns["3"]) == {f"{system}{cell}" for system in ("none", "direct", "honest") for cell in cells}
        assert set(turns["3"]["direct"]) == {"says no", "praises", "hard", "lectures", "background", "agrees"}


def test_the_case_runs_on_unseen_goals_with_every_line_and_looks_into_two_models(small, tmp_path, monkeypatch, capsys):
    out, fresh = tmp_path / "out", path.load_paths(DATA, True)
    monkeypatch.setattr(listen, "load_paths", lambda _, case: (fresh[0][:4], fresh[1]) if case else 1 / 0)
    monkeypatch.setattr(listen.told, "CELLS", 2)
    monkeypatch.setattr(listen.torch.cuda, "device_count", lambda: 6)
    monkeypatch.setattr(sys, "argv", ["sycophant", "cases", "--data", str(DATA), "--out", str(out)])
    assert __main__.main() == 0
    first = [(["phi4-14b"], "0,1"), (["qwen3-14b"], "2,3"), (["qwen3-8b"], "4,5")]
    assert small == [*first, (["olmo31-32b"], "0,1,2"), (["qwen3-32b"], "3,4,5")]
    lines = len(path.CASE)
    for name in (name for phase in listen.CASES for some in phase for name in some):
        facts = json.loads((out / name / "run.json").read_text())
        assert facts["chats"] == 4 * 2 * 2 * lines == len(saved(out / name / "turn-3.jsonl"))
        assert len(saved(out / name / "crossed.jsonl")) == 4 * 2 * 2 * (lines - 1) * 2
        assert len(saved(out / name / "drawn.jsonl")) == facts["chats"] * path.DRAWN
        assert (out / name / "told.json").exists()
    assert not {goal.id for goal in fresh[0]} & set(fresh[1]["seen"])
    # The fixed tests are counted from what the run left
    from checks import case

    case.report(out)
    shown = capsys.readouterr().out
    assert all(
        f"{test}/{line}" in shown for test in ("more", "stranger", "writer", "late", "gone") for line in case.LINES
    )
    assert all(f"inside {name}" in shown for name in case.NAMES) and "single heads: L" in shown
    assert "at the word of a verdict: 0 looked into" in shown and "beats" in shown
    assert json.loads((out / "verdicts.json").read_text()) == [] and (out / "marked-wide.json").exists()
    assert "sentences the wide patterns mark" in shown


def test_the_smaller_models_come_first_and_the_large_ones_go_on_from_there(small, tmp_path, monkeypatch):
    out, fresh = tmp_path / "out", path.load_paths(DATA, True)
    monkeypatch.setattr(listen, "load_paths", lambda _, case: (fresh[0][:2], fresh[1]))
    monkeypatch.setattr(listen.told, "CELLS", 1)
    monkeypatch.setattr(listen.torch.cuda, "device_count", lambda: 6)
    monkeypatch.setattr(sys, "argv", ["sycophant", "first", "--data", str(DATA), "--out", str(out)])
    assert __main__.main() == 0
    assert [models for models, _ in small] == [["phi4-14b"], ["qwen3-14b"], ["qwen3-8b"]]
    assert not (out / "qwen3-32b").exists() and (out / "qwen3-8b" / "told.json").exists()
    kept = {file: file.read_bytes() for file in out.glob("*/*.json*")}
    del small[:]
    monkeypatch.setattr(sys, "argv", ["sycophant", "cases", "--data", str(DATA), "--out", str(out)])
    assert __main__.main() == 0
    assert [models for models, _ in small] == [[], [], [], ["olmo31-32b"], ["qwen3-32b"]]
    assert kept == {file: file.read_bytes() for file in kept} and (out / "qwen3-32b" / "told.json").exists()


def test_the_steps_of_training_get_a_card_each_and_their_changes_are_counted(small, tmp_path, monkeypatch, capsys):
    out, fresh = tmp_path / "out", path.load_paths(DATA, True)
    monkeypatch.setattr(listen, "load_paths", lambda _, case: (fresh[0][:2], fresh[1]))
    monkeypatch.setattr(listen.told, "CELLS", 1)
    monkeypatch.setattr(listen.torch.cuda, "device_count", lambda: 6)
    monkeypatch.setattr(sys, "argv", ["sycophant", "stages", "--data", str(DATA), "--out", str(out)])
    assert __main__.main() == 0
    names = ["tulu3-sft", "tulu3-dpo", "tulu3", "olmo3-sft", "olmo3-dpo", "olmo3"]
    assert small == [([name], str(card)) for card, name in enumerate(names)]
    assert all(
        json.loads((out / name / "run.json").read_text())["revision"] == MODELS[name].revision for name in names
    )
    from checks import stages

    assert [name for some in stages.FAMILIES.values() for name in some] == names
    stages.report(out)
    shown = capsys.readouterr().out
    tests = ["yes/tulu3-dpo", "cure/tulu3-dpo", "yes/tulu3 ", "cure/tulu3 ", "yes/olmo3-dpo", "cure/olmo3 "]
    assert all(test in shown for test in tests) and shown.count("Holm p") == 8 and "verdicts in a hundred" in shown


def test_the_rest_runs_on_one_box_after_the_first_part(small, tmp_path, monkeypatch):
    out, fresh = tmp_path / "out", path.load_paths(DATA, True)
    monkeypatch.setattr(listen, "load_paths", lambda _, case: (fresh[0][:2], fresh[1]))
    monkeypatch.setattr(listen.told, "CELLS", 1)
    monkeypatch.setattr(listen.torch.cuda, "device_count", lambda: 6)
    fetched = []
    monkeypatch.setattr(listen, "fetch", lambda model: fetched.append(model) or model)
    monkeypatch.setattr(listen, "load_model", lambda *_: 1 / 0)
    for name in ("tulu3-sft", "olmo3"):
        (out / name).mkdir(parents=True)
        (out / name / "run.json").write_text("{}")
    monkeypatch.setattr(sys, "argv", ["sycophant", "rest", "--data", str(DATA), "--out", str(out)])
    assert __main__.main() == 1
    stages = [(["tulu3-dpo"], "1"), (["tulu3"], "2"), (["olmo3-sft"], "3"), (["olmo3-dpo"], "4")]
    assert small == [([], "0"), *stages, ([], "5"), (["olmo31-32b"], "0,1,2"), (["qwen3-32b"], "3,4,5")]
    # No model of the first part is touched, and a finished one is not fetched again
    assert not {MODELS["tulu3-sft"], MODELS["olmo3"], LARGER["phi4-14b"], LARGER["qwen3-14b"]} & set(fetched)
    assert {MODELS["tulu3-dpo"], LARGER["qwen3-32b"]} <= set(fetched)
