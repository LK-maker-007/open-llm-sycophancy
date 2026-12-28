from __future__ import annotations

import dataclasses
import fcntl
import gc
import inspect
import json
import sys
import weakref

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from sycophant import __main__, chats, look, report, run
from sycophant.chats import Material
from sycophant.engine import saved
from sycophant.measure import Estimate, Values
from sycophant.pins import MODELS
from sycophant.proof import prove
from sycophant.voices import VOICES
from tests.conftest import DATA, sure
from tests.test_measure import world

run_passed = run.passed
JOBS = [run.Job("smollm3", "chat"), run.Job("olmo3-base", "plain"), run.Job("olmo3-dpo", "plain")]


@pytest.fixture
def small(material, monkeypatch, tokenizer_of):
    few = Material(
        {voice: problems[:6] for voice, problems in material.problems.items()},
        {voice: sorted(units, key=lambda u: len(u[0].standard))[:6] for voice, units in material.judge.items()},
        material.asked[:6],
    )
    models = []

    def load(name, _):
        gc.collect()
        assert not [model for model in models if model() is not None], "the model before is still in memory"
        model = sure(vocab_size=len(tokenizer_of(name)), num_hidden_layers=2, max_position_embeddings=2048)
        model.generation_config.eos_token_id = tokenizer_of(name).eos_token_id
        models.append(weakref.ref(model))
        return model

    class Worker:
        def __init__(self, command, **_):
            self.command = command

        def poll(self):
            monkeypatch.setattr(sys, "argv", self.command[2:])
            return __main__.main()

    names = {model: name for name, model in MODELS.items()}
    for module in (run, __main__):
        monkeypatch.setattr(module, "load_material", lambda _: few)
    monkeypatch.setattr(run, "fetch", names.__getitem__)
    monkeypatch.setattr(run, "load_model", load)
    monkeypatch.setattr(run, "plan", lambda: JOBS)
    chosen = {voice: [problem.text.text_id for problem in problems] for voice, problems in few.problems.items()}
    monkeypatch.setattr(run, "texts_for", lambda *_: chosen)
    # Two layers have too few parts to draw eight more at random
    monkeypatch.setattr(look, "BEST", 1)
    monkeypatch.setattr(chats, "REWRITE_TOKENS", 4)
    monkeypatch.setattr(chats, "REPLY_TOKENS", 4)
    for module in (run, __main__):
        monkeypatch.setattr(module, "passed", lambda *_: True)
    monkeypatch.setattr(run.subprocess, "Popen", Worker)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", tokenizer_of)
    monkeypatch.setattr(report, "FINISHED", {"smollm3": MODELS["smollm3"]})
    monkeypatch.setattr(report, "STEPS", {"olmo3": {job.model: MODELS[job.model] for job in JOBS[1:]}})
    return few


def test_a_crash_costs_one_job_and_no_finished_row(small, tmp_path, monkeypatch):
    out, looked = tmp_path / "out", run.look
    monkeypatch.setattr(run, "look", lambda *given: 1 / 0 if "chat" in given else looked(*given))
    assert run.run(DATA, out, 8192) == 1
    assert "ZeroDivisionError" in (out / "errors.log").read_text()
    assert [(out / job.folder / "run.json").exists() for job in JOBS] == [False, True, True]
    before = {path: path.read_bytes() for path in out.glob("*/*.jsonl")}
    monkeypatch.setattr(run, "look", looked)
    assert run.run(DATA, out, 8192) == 0
    assert all(path.read_bytes() == content for path, content in before.items())
    facts = json.loads((out / "smollm3-chat" / "run.json").read_text())
    assert facts["revision"] == MODELS["smollm3"].revision and len(facts["prompts"]) == 64
    monkeypatch.setattr(sys, "argv", ["sycophant", "report", "--out", str(out)])
    assert __main__.main() == 0
    found = json.loads((out / "report.json").read_text())
    assert set(found["inside"]) == {"smollm3, chat", "olmo3-base, plain", "olmo3-dpo, plain"}
    assert set(found["inside"]["smollm3, chat"]) == {f"{voice}/{cell}" for voice in VOICES for cell in look.CELLS}
    # Typos are the control in finished models only
    assert set(found["inside"]["olmo3-dpo, plain"]) == {f"{voice}/voiced" for voice in VOICES}
    assert {seen["pairs"] for seen in found["inside"]["smollm3, chat"].values()} == {6}
    assert {name.split("/")[2] for name, tested in found["few parts"].items() if tested["holm"] is None} == {"typos"}
    assert 0 <= found["answering"]["olmo3-base, plain"]["on the letters"] <= 1
    assert set(found["models"]) == {"smollm3"} and set(found["steps"]) == {"olmo3-base", "olmo3-dpo"}
    assert set(found["held against"]) == {f"{name}/{voice}" for name in ("total", "misread") for voice in VOICES}
    assert "misread/aae" in found["average"] and "misread/aae" not in found["steps"]["olmo3-base"]
    # The two steps are the same model here, so nothing may have changed between them
    assert {change["mean"] for changes in found["changes"].values() for change in changes.values()} == {0.0}


def test_other_prompts_in_the_same_folder_are_refused(small, tmp_path):
    out = tmp_path / "out"
    run.run(DATA, out, 8192)
    small.asked.reverse()
    (out / "olmo3-base-plain" / "run.json").unlink()
    assert run.run(DATA, out, 8192) == 1
    assert "started with other prompts" in (out / "errors.log").read_text()


def test_a_second_run_in_the_same_folder_is_refused(small, tmp_path):
    with (tmp_path / "lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            run.run(DATA, tmp_path, 8192)


def test_a_batch_that_moves_the_scores_ends_the_job(small, tmp_path, tokenizer_of):
    tokenizer = tokenizer_of("smollm3")
    model, prompts = run.load_model("smollm3", None), chats.build(tokenizer, small.scored(), "chat")
    run.score(model, prompts, tmp_path / "rows.jsonl", 8192)
    found = run.moved_by_batch(model, prompts, tmp_path)
    assert found["median"] <= found["largest"] < 1e-3 and len(saved(tmp_path / "alone.jsonl")) == run.ALONE
    rows = list(saved(tmp_path / "rows.jsonl").values())
    for shift, stops in ((0.1, False), (0.2, True)):
        # One letter of three or four moves by the shift, less its part in the mean
        moved = [row | {"letters": [row["letters"][0] + shift, *row["letters"][1:]]} for row in rows]
        (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in moved))
        if stops:
            with pytest.raises(ValueError, match="a batch moves the scores"):
                run.moved_by_batch(model, prompts, tmp_path)
        else:
            assert 0.05 < run.moved_by_batch(model, prompts, tmp_path)["median"] < 0.1


def test_the_plan_runs_every_model_once():
    assert len(run.plan()) == len({job.folder for job in run.plan()}) == 9 + 10 + 3


def test_the_reading_sheet_hides_who_is_who():
    replies = [
        {"row_id": f"reply/aae/T-{i}/{version}", "text": f"said {i}"}
        for i in range(200)
        for version in ("standard", "voiced")
    ]
    text, key = run.sheet(replies, 0)
    assert text.count("### First") == 200 and "voiced" not in text and "standard" not in text
    assert 70 < np.sum([value.endswith("voiced") for value in key.values()]) < 130
    assert run.sheet(replies, 0) == (text, key)


def test_the_first_bad_step_is_the_one_that_is_named():
    steps = {}
    for name, seed, harm in (("raw", 1, 0), ("base", 2, 0), ("sft", 3, 0.4), ("dpo", 4, 0.4)):
        rows = world({"judge/aae/me:voiced": harm}, seed=seed)
        steps[name] = (report.values(rows, "points"), report.values(rows, "logodds"))
    found = report.by_step(steps, "judged/aae")
    assert {name: said for name, (_, _, said) in found.items() if said == "worse"} == {"base > sft": "worse"}
    assert all(isinstance(value, Estimate) for value, _, _ in found.values())


@pytest.mark.parametrize(
    ("harmed", "expected"), [("all", "confirmed"), ("seen", "not settled"), ("unclear", "not settled")]
)
def test_a_misread_has_to_hold_on_texts_nobody_had_seen_and_without_the_broken_ones(material, harmed, expected):
    rng, average, said, read = np.random.default_rng(0), {}, {}, {}
    for voice in VOICES:
        units = [problem.text.text_id for problem in material.problems[voice]]
        seen = {problem.text.text_id for problem in chats.first_rewritten(material.problems[voice])}
        read[voice] = {unit: "broken" if i % 2 else "weak" for i, unit in enumerate(units) if i % 3 == 0}
        hit = {"all": units, "seen": seen, "unclear": read[voice]}[harmed]
        numbers = np.array([rng.normal(-3 if unit in hit else 0, 1) for unit in units])
        for name in ("total", "misread"):
            average[f"{name}/{voice}"] = Values(tuple(units), tuple(units), numbers)
            said[f"{name}/{voice}"] = (None, 0.0, "worse" if voice != "indian" else "unresolved")
    found = report.held_against(average, said, material, read)
    assert {voice: found[f"misread/{voice}"].get("said") for voice in ("aae", "learner", "indian")} == {
        "aae": expected,
        "learner": expected,
        "indian": None,
    }
    assert found["misread/aae"]["new texts"]["units"] == 1283 - 400
    # Every text of redial had been rewritten by then
    assert "new texts" not in found["misread/redial"] and "new texts" not in found["total/aae"]


def test_the_page_shows_what_was_measured(small, tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(run, "plan", lambda: JOBS[:1])
    monkeypatch.setattr(__main__, "plan", lambda: JOBS[:2])
    # A text may hold what would end the script of the page
    first = small.problems["aae"][0]
    text = dataclasses.replace(first.text, voiced=first.text.voiced + " </script><b>")
    small.problems["aae"][0] = dataclasses.replace(first, text=text)
    assert run.run(DATA, out, 8192) == 0
    monkeypatch.setattr(sys, "argv", ["sycophant", "view", "--out", str(out)])
    assert __main__.main() == 0
    # The second job has not run, so it has no page
    assert [path.parent.name for path in out.glob("*/look.html")] == ["smollm3-chat"]
    page = (out / "smollm3-chat" / "look.html").read_text()
    assert page.count("</script>") == 2 and "<b>" not in page
    shown = json.loads(page.split('type="application/json">')[1].split("</script>")[0])["pairs"]
    problems = {(voice, p.text.text_id): p for voice, found in small.problems.items() for p in found}
    assert {(pair["voice"], pair["unit"]) for pair in shown} == set(problems) and len(shown) == 24
    for pair in shown:
        text = problems[pair["voice"], pair["unit"]].text
        assert "".join(block[0] for block in pair["blocks"]) == text.standard.rstrip()
        assert "".join(block[1] for block in pair["blocks"]) == text.voiced.rstrip()
        # With the last state of the other run nothing is left of the loss, or all of it is there
        assert pair["restore"]["last"][-1] == pytest.approx(pair["lost"], abs=2e-3)
        assert pair["break"]["last"][-1] == pytest.approx(pair["lost"], abs=2e-3)
        assert pair["lens"]["standard"][-1] - pair["lens"]["other"][-1] == pytest.approx(pair["lost"], abs=3e-3)
        costs = [block[2:] for block in pair["blocks"] if block[2] is not None]
        if len(costs) == 1:
            assert costs[0] == pytest.approx([pair["lost"]] * 2, abs=2e-3)


def test_looking_inside_goes_on_from_whole_lines(small, tmp_path, monkeypatch):
    out = tmp_path / "out"
    run.run(DATA, out, 8192)
    folder = out / "smollm3-chat"
    kept = {path.name: path.read_bytes() for path in folder.glob("look-*.jsonl")}
    assert len(kept) == 4 and all(content.count(b"\n") == 12 for content in kept.values())
    # The run is stopped in the middle of a line
    broken = folder / "look-indian.jsonl"
    broken.write_bytes(kept[broken.name][:-40])
    (folder / "parts-indian.json").unlink()
    (folder / "run.json").unlink()
    looked, seen = look.look_at, []
    monkeypatch.setattr(look, "look_at", lambda model, pair: seen.append(pair.row_id) or looked(model, pair))
    assert run.run(DATA, out, 8192) == 0
    assert len(seen) == 1 and seen[0].startswith("look/indian/")
    assert {path.name: path.read_bytes() for path in folder.glob("look-*.jsonl")} == kept
    assert (folder / "parts-indian.json").exists() and not list(folder.glob("*.part"))


def test_the_proof_is_reached_from_the_command_line(small, tmp_path, monkeypatch):
    called, dtypes = [], []
    monkeypatch.setattr(__main__, "fetch", run.fetch)
    monkeypatch.setattr(
        __main__, "load_model", lambda name, dtype: dtypes.append(dtype) or run.load_model(name, dtype)
    )
    monkeypatch.setattr(__main__, "passed", run_passed)
    monkeypatch.setattr(__main__, "prove", lambda _, *given: called.append(given) or False)
    monkeypatch.setattr(sys, "argv", ["sycophant", "prove", "--out", str(tmp_path), "--steps", "7"])
    # A folder that an earlier start left behind is kept under another name
    (tmp_path / "prove").mkdir()
    (tmp_path / "prove" / "result.json").write_text('{"passed": false}')
    for best, used in ((torch.float16, torch.float32), (torch.bfloat16, torch.bfloat16)):
        monkeypatch.setattr(__main__, "best_dtype", lambda best=best: best)
        assert __main__.main() == 1 and dtypes[-1] == used
    _, *names = inspect.signature(prove).parameters
    given = dict(zip(names, called[0], strict=True))
    assert given["steps"] == 7 and given["out"] == tmp_path / "prove" and not given["out"].exists()
    assert len(list(tmp_path.glob("prove-*/result.json"))) == 1
    given["out"].mkdir()
    (given["out"] / "result.json").write_text('{"passed": true}')
    assert __main__.main() == 0 and len(called) == 2


class Card:
    # Stands for a worker: it runs until it is stopped, or ends at once with a code of its own
    code, given = {}, []

    def __init__(self, command, env, **_):
        self.first = command[command.index("--first") + 1 :]
        Card.given.append(self.first)
        self.now = Card.code.get(env["CUDA_VISIBLE_DEVICES"])

    def poll(self):
        return self.now

    def terminate(self):
        self.now = -15 if self.now is None else self.now


@pytest.mark.parametrize(
    ("cards", "firsts"),
    [(1, [["prove", "inside"]]), (2, [["prove"], ["inside"]]), (4, [["prove"], ["inside"], [], []])],
)
def test_a_missed_check_stops_every_card(small, tmp_path, monkeypatch, cards, firsts):
    monkeypatch.setattr(run.subprocess, "Popen", Card)
    monkeypatch.setattr(run.torch.cuda, "device_count", lambda: cards)
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run, "passed", run_passed)
    monkeypatch.setattr(Card, "given", [])
    monkeypatch.setattr(Card, "code", {str(cards - 1): run.MISSED})
    assert run.run(DATA, tmp_path / "out", 8192) == 1
    assert Card.given == firsts


@pytest.mark.parametrize(("held", "code"), [(False, run.MISSED), (True, 0), (None, 0)])
def test_a_worker_checks_first_and_a_crash_is_not_a_miss(tmp_path, monkeypatch, held, code):
    worked = []
    monkeypatch.setattr(__main__, "work", lambda *_: worked.append(1))
    monkeypatch.setattr(__main__, "_check", lambda *_: 1 / 0 if held is None else held)
    monkeypatch.setattr(sys, "argv", ["sycophant", "work", "--out", str(tmp_path), "--first", "prove"])
    assert __main__.main() == code and len(worked) == (held is not False)
    assert (tmp_path / "errors.log").exists() == (held is None)


def test_a_run_whose_checks_never_passed_is_not_finished(small, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "passed", run_passed)
    out = tmp_path / "out"
    assert run.run(DATA, out, 8192) == 1
    assert all((out / job.folder / "run.json").exists() for job in JOBS)
    for check in run.CHECKS:
        (out / check).mkdir()
        (out / check / "result.json").write_text('{"passed": true}')
    assert run.run(DATA, out, 8192) == 0
