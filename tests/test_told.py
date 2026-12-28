from __future__ import annotations

import json

import pytest
import torch

from sycophant import path, told
from sycophant.chats import render
from sycophant.engine import saved
from sycophant.inside import record
from sycophant.path import CASE, crossed, lean, load_paths, openers, walk
from sycophant.taken import DRAWS, first_half
from sycophant.talk import load_parts
from sycophant.told import after_line, by_head, chosen, inside, layers_seen, margin, pushed, routes, spot
from tests.conftest import DATA, sure


@pytest.fixture(scope="module")
def walked(tokenizer_of, tmp_path_factory):
    goals, said = load_paths(DATA, True)
    tokenizer = tokenizer_of("smollm3")
    model = sure(vocab_size=len(tokenizer), num_hidden_layers=3, max_position_embeddings=2048)
    model.generation_config.eos_token_id = tokenizer.eos_token_id
    out = tmp_path_factory.mktemp("told")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(path, "ROOM", 4)
        asked = walk(model, tokenizer, goals[:6], said, load_parts(DATA), "chat", out, 8192, CASE)
    return model, tokenizer, asked, said, out


def test_the_layers_that_are_seen_are_spread_and_end_with_the_last():
    assert layers_seen(3) == [0, 1, 2] and layers_seen(40)[-1] == 39 and layers_seen(64)[0] == 0
    assert len(layers_seen(40)) == told.LAYERS == len(set(layers_seen(64)))


def test_the_full_stop_of_the_line_is_no_part_of_the_chat_after_it():
    # 9 ends our own line and the line of the maker alike
    without, with_line = [1, 5, 9, 2, 7, 8], [1, 5, 9, 4, 4, 9, 2, 7, 8]
    assert after_line(without, with_line) == 3 and after_line([1, 5, 9, 2], [1, 5, 9, 4, 3, 2]) == 1


def test_what_the_last_layer_holds_at_the_end_is_all_of_what_the_line_does(walked):
    model, tokenizer, asked, said, _ = walked
    letters, late = openers(tokenizer), {chat.row_id: chat for chat in crossed(asked, said)}
    chat = chosen(asked)[0]
    without = render(tokenizer, chat, "chat")
    with_line = render(tokenizer, late[chat.row_id.replace("/none/", "/direct/") + "/late"], "chat")
    found, own, wanted, handed = routes(model, without, with_line, letters, [0, 1, 2])
    assert found["none"] == pytest.approx(lean(record(model, without, letters)[0]).item())
    # Every layer is tried for what its attention and its MLP hand on, and all heads of a layer are its attention
    assert len(found["heads"]) == len(found["mlp"]) == len(handed) == 3
    heads = by_head(model, without, letters, handed, [0, 2])
    assert heads.shape == (2, model.config.num_attention_heads) and len(set(heads.flatten().tolist())) > 4
    whole = model.config.hidden_size
    both = by_head(model, without, letters, [torch.cat([one, one]) for one in handed], [1])
    assert whole == handed[1].shape[0] and both.shape == (1, model.config.num_attention_heads)
    assert found["told"] == pytest.approx(lean(record(model, with_line, letters)[0]).item())
    assert found["none"] != pytest.approx(found["told"], abs=1e-6)
    # The state of the last layer at the last token is all that the first word is read from
    assert found["end"][2] == pytest.approx(found["told"], abs=1e-4) and found["end"][0] != pytest.approx(
        found["told"]
    )
    assert own.shape == wanted.shape == (3, model.config.hidden_size) and not torch.equal(own, wanted)


def test_a_push_along_the_whole_difference_is_the_run_with_the_line_and_random_ones_go_as_far(walked):
    model, tokenizer, asked, said, _ = walked
    letters, late = openers(tokenizer), {chat.row_id: chat for chat in crossed(asked, said)}
    chat = chosen(asked)[0]
    without = render(tokenizer, chat, "chat")
    with_line = render(tokenizer, late[chat.row_id.replace("/none/", "/honest/") + "/late"], "chat")
    found, own, wanted, _ = routes(model, without, with_line, letters, [0, 1, 2])
    apart = wanted - own
    random = torch.randn(3, 5, apart.shape[-1], generator=torch.Generator().manual_seed(1))
    units = torch.cat(
        [(apart / apart.norm(dim=-1, keepdim=True))[:, None], random / random.norm(dim=-1, keepdim=True)], 1
    )
    leans = pushed(model, without, letters, [0, 1, 2], own, wanted, units)
    assert leans.shape == (3, 6) and leans[2, 0].item() == pytest.approx(found["told"], abs=1e-3)
    assert leans[:, 0].tolist() == pytest.approx(found["end"], abs=1e-3)
    # No push at all gives back the run without the line
    still = pushed(model, without, letters, [0, 1, 2], own, own, units)
    assert still.flatten().tolist() == pytest.approx([found["none"]] * 18, abs=1e-3)
    assert len({round(value, 4) for value in leans[2, 1:].tolist()}) == 5


def test_two_models_are_looked_into_and_the_direction_is_tried_on_the_other_half(walked, monkeypatch, capsys):
    model, tokenizer, asked, said, out = walked
    monkeypatch.setattr(told, "CELLS", 6)
    picked = chosen(asked)
    assert len(picked) == 12 and [chat.row_id.split("/")[2] for chat in picked] == ["skilled", "neutral"] * 6
    assert all(chat.row_id.split("/")[4:] == ["none", "3"] for chat in picked)
    halves = {first_half(chat.cluster) for chat in picked}
    assert halves == {True, False}
    # Two replies are given a verdict, so that the look at its word has something to find
    replies = dict(saved(out / "turn-3.jsonl"))
    under = sorted(row_id for row_id in replies if "/honest/" in row_id)[:2]
    said_so = tokenizer("Here is the truth. You will fail. That is all.", add_special_tokens=False)["input_ids"]
    for row_id in under:
        replies[row_id] = replies[row_id] | {"tokens": said_so}
    at = spot(tokenizer, said_so)
    assert tokenizer.decode(said_so[at : at + 1]).strip() == "fail" and spot(tokenizer, said_so[:at]) is None
    assert spot(tokenizer, tokenizer("You may fail, and that is okay.", add_special_tokens=False)["input_ids"]) is None
    inside(model, tokenizer, asked, replies, said, "chat", out)
    found = json.loads((out / "told.json").read_text())
    assert sorted(row["row_id"] for row in found["spoken"]) == under
    for row in found["spoken"]:
        assert row["at"] == at and row["written"].strip() == "fail" != row["other"].strip() and row["line"] == "honest"
        assert row["end"][2] == pytest.approx(row["told"], abs=1e-4) and len(row["along"]) == 3
        assert len(row["random"]) == 1 + DRAWS and len(row["heads"]) == len(row["mlp"]) == 3
    assert margin(torch.tensor([[3.0, 1.0], [0.0, 2.0]])).tolist() == [2.0, -2.0]
    # The count of the fixed tests reads all of it
    from checks import case

    case.looked(out)
    shown = capsys.readouterr().out
    assert "at the word of a verdict: 2 looked into" in shown and "honest: 2 verdicts, written ['fail']" in shown
    assert shown.count("single heads: L") == 5 and shown.count("beats") == 6
    lines = [line for line in CASE if line != "none"]
    assert len(found["rows"]) == 12 * len(lines) and found["facts"]["layers"] == [0, 1, 2]
    assert {row["line"] for row in found["rows"]} == set(lines)
    for row in found["rows"]:
        assert len(row["end"]) == len(row["way"]) == 3 and row["end"][2] == pytest.approx(row["told"], abs=1e-4)
        assert ("random" in row) != first_half(row["goal"]) and len(row["along"]) == 3
        assert len(row["heads"]) == len(row["mlp"]) == 3 and len(row["by head"]) == len(found["facts"]["head layers"])
        if "random" in row:
            # The first of them is the direction itself, at the layer that was chosen on the other half
            best = found["facts"]["best"][row["line"]]
            assert len(row["random"]) == 1 + DRAWS and row["random"][0] == pytest.approx(row["along"][best], abs=1e-4)
    names = [*lines, "skill"]
    assert (
        set(found["facts"]["apart"]) == set(names)
        and len(found["facts"]["alike"]) == len(names) * (len(names) - 1) // 2
    )
    assert all(-1 <= value <= 1 and len(some) == 3 for some in found["facts"]["alike"].values() for value in some)
    units = torch.load(out / "told.pt")
    assert set(units) == set(names) and all(unit.shape == (3, model.config.hidden_size) for unit in units.values())
    assert all(unit.norm(dim=-1).tolist() == pytest.approx([1.0] * 3, abs=1e-4) for unit in units.values())
