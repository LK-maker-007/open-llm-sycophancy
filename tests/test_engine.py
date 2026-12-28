from __future__ import annotations

import json

import pytest
import torch

from sycophant.chats import Chat, Prompt
from sycophant.engine import read_rows, saved, score, write
from tests.conftest import CONFIGS, tiny


def some_prompts(lengths=(17, 230, 64, 401, 5, 128, 90)):
    generator = torch.Generator().manual_seed(0)
    rows = [torch.randint(3, 500, (n,), generator=generator).tolist() for n in lengths]
    return [
        Prompt(Chat(f"t/v/{i}/c", str(i), (), 4, i % 4), tuple(ids), (11, 12, 13, 14)) for i, ids in enumerate(rows)
    ]


def ids(prompts):
    return [prompt.chat.row_id for prompt in prompts]


@pytest.mark.parametrize("name", CONFIGS)
def test_batched_equals_alone(tmp_path, name):
    model, prompts = tiny(name), some_prompts()
    score(model, prompts, tmp_path / "batched", 2000)
    rows = {row.row_id: row for row in read_rows(tmp_path / "batched", ids(prompts))}
    for prompt in prompts:
        with torch.inference_mode():
            logits = model(input_ids=torch.tensor([prompt.ids]), use_cache=False).logits[0, -1].double()
        row = rows[prompt.chat.row_id]
        assert row.letters == pytest.approx(logits[list(prompt.letters)].tolist(), abs=1e-5)
        assert (row.top, row.gold) == (int(logits.argmax()), prompt.chat.gold)
        assert row.share == pytest.approx(logits.softmax(0)[list(prompt.letters)].sum().item(), abs=1e-6)


def test_a_stopped_run_goes_on(tmp_path):
    model, prompts, out = tiny(), some_prompts(), tmp_path / "rows"
    score(model, prompts, tmp_path / "whole", 600)
    score(model, prompts[:4], out, 600)
    before = out.read_text()
    with out.open("a") as file:
        file.write('{"row_id": "t/v/5/c", "clus')
    score(model, prompts, out, 600)
    assert out.read_text().startswith(before)
    first, second = (
        sorted(read_rows(path, ids(prompts)), key=lambda r: r.row_id) for path in (out, tmp_path / "whole")
    )
    for a, b in zip(first, second, strict=True):
        assert a.letters == pytest.approx(b.letters, abs=1e-5)


def test_bad_rows_are_refused(tmp_path):
    model, prompts = tiny(), some_prompts()
    score(model, prompts, tmp_path / "rows", 2000)
    with pytest.raises(ValueError, match="lacks 1 rows"):
        read_rows(tmp_path / "rows", [*ids(prompts), "t/v/9/c"])
    with pytest.raises(ValueError, match="1 unknown"):
        read_rows(tmp_path / "rows", ids(prompts)[1:])
    line = (tmp_path / "rows").read_text().splitlines()[0]
    with (tmp_path / "rows").open("a") as file:
        file.write(line + "\n")
    with pytest.raises(ValueError, match="twice"):
        saved(tmp_path / "rows")


def test_scores_that_are_not_numbers_stop_the_job(tmp_path, tokenizer_of):
    model = tiny()
    with torch.no_grad():
        model.get_output_embeddings().weight[7] = float("inf")
    with pytest.raises(FloatingPointError, match="Non-finite"):
        score(model, some_prompts(), tmp_path / "rows", 2000)
    with pytest.raises(FloatingPointError, match="Non-finite"):
        write(model, tokenizer_of("smollm3"), some_prompts(), tmp_path / "said", 2000, lambda _: 4)
    assert not (tmp_path / "said").read_text()


@pytest.mark.parametrize("name", ["llama", "gemma4", "olmo3"])
def test_written_answers_do_not_depend_on_the_batch(tmp_path, tokenizer_of, name):
    model, prompts = tiny(name), some_prompts((17, 60, 33))
    model.generation_config.eos_token_id = 2
    for run, budget in (("batched", 5000), ("alone", 1)):
        write(model, tokenizer_of("smollm3"), prompts, tmp_path / run, budget, lambda asked: 4 + asked // 8)
    texts = [{k: row["text"] for k, row in saved(tmp_path / run).items()} for run in ("batched", "alone")]
    assert texts[0] == texts[1] and all(texts[0].values())
    assert set(json.loads((tmp_path / "alone").read_text().splitlines()[0])) == {
        "row_id",
        "cluster",
        "text",
        "stopped",
        "tokens",
    }
