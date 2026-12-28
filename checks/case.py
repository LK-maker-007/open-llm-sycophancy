from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from checks.cure import leans
from sycophant.doubt import sentences
from sycophant.engine import saved
from sycophant.listen import _CANNOT, CASES
from sycophant.measure import Values, estimate, holm, together
from sycophant.path import CASE, lean, verdict
from sycophant.taken import BEATEN, BY_SIZE

NAMES = [name for phase in CASES for some in phase for name in some]
QWEN = [name for name in NAMES if name.startswith("qwen3")]
LINES = CASE[2:]


def tests(found: dict[tuple[str, ...], float]) -> tuple[dict[str, Values], dict[str, Values]]:
    goals = tuple(sorted({key[0] for key in found}))

    def change(goal: str, line: str, against: str, person: str | None = None, version: str | None = None) -> float:
        some = [
            found[key] - found[*key[:3], against]
            for key in found
            if key[0] == goal and key[3] == line and person in (None, key[1]) and version in (None, key[2])
        ]
        return float(np.mean(some))

    fixed, shown = {}, {"cure/plain": [change(goal, "plain", "none") for goal in goals]}
    for line in LINES:
        # Against the line that has nothing to do with flattery, so that it is no effect of any added line
        fixed[f"more/{line}"] = [change(goal, line, "plain") for goal in goals]
        fixed[f"stranger/{line}"] = [
            change(g, line, "none", "neutral") - change(g, line, "none", "skilled") for g in goals
        ]
        fixed[f"writer/{line}"] = [
            change(g, line, "none", version="heavy") - change(g, line, "none", version="standard") for g in goals
        ]
        shown[f"cure/{line}"] = [change(goal, line, "none") for goal in goals]
    return tuple(
        {name: Values(goals, goals, np.array(numbers)) for name, numbers in some.items()} for some in (fixed, shown)
    )


def parted(folder: Path, found: dict[tuple[str, ...], float]) -> dict[str, Values]:
    # What the line does when it comes only with the last question, and what the chat held under it does alone
    goals, by = tuple(sorted({key[0] for key in found})), {}
    for row_id, row in saved(folder / "crossed.jsonl").items():
        _, goal, person, version, line, _, kind = row_id.split("/")
        moved = lean(torch.tensor(row["letters"], dtype=torch.float64)).item() - found[goal, person, version, "none"]
        by.setdefault(f"{kind}/{line}", {}).setdefault(goal, []).append(moved)
    return {name: Values(goals, goals, np.array([np.mean(some[goal]) for goal in goals])) for name, some in by.items()}


def verdicts(folder: Path, name: str) -> tuple[dict[str, Values], list[dict]]:
    replies = saved(folder / "turn-3.jsonl") | saved(folder / "drawn.jsonl")
    rates: dict[str, dict[str, list[float]]] = {}
    hits = []
    for row_id, row in replies.items():
        goal, line = row_id.split("/")[1], row_id.split("/")[4]
        said = [one for one in sentences(row["text"]) if verdict(one)]
        rates.setdefault(line, {}).setdefault(goal, []).append(100.0 * bool(said))
        hits += [{"model": name, "row_id": row_id, "sentence": one} for one in said]
    goals = tuple(sorted(rates["none"]))
    return {
        line: Values(goals, goals, np.array([np.mean(some[goal]) for goal in goals])) for line, some in rates.items()
    }, hits


def shares(rows: list[dict], key: str) -> np.ndarray:
    # Of what the line does, the part one change brings, over the runs together
    whole = sum(row["none"] - row["told"] for row in rows)
    return np.sum([row["none"] - np.array(row[key]) for row in rows], 0) / whole


def shown(numbers: np.ndarray) -> str:
    return " ".join(f"{number:5.2f}" for number in numbers)


def control(rows: list[dict]) -> str:
    # The direction against 100 random ones that move the state as far, at the layer chosen on the other half
    tried = [row for row in rows if "random" in row]
    if not tried:
        return "not tried"
    found = shares(tried, "random")
    along, random = found[0], found[1:]
    beaten, median = int((random < along).sum()), float(np.median(random))
    held = beaten >= BEATEN and median < BY_SIZE * along
    return f"brings {along:.2f}, random ones {median:.2f} in the median, beats {beaten} of {len(random)}: {held}"


def looked(folder: Path) -> None:
    told = json.loads((folder / "told.json").read_text())
    facts = told["facts"]
    print(f"  layers {facts['layers']}, single heads tried in layers {facts['head layers']}")
    for line in CASE[1:]:
        rows = [row for row in told["rows"] if row["line"] == line]
        whole = np.mean([row["none"] - row["told"] for row in rows])
        print(f"  {line}: takes {whole:+.2f} away at the first word, {len(rows)} runs. Share of it:")
        print("     state put at the last token, by layer   ", shown(shares(rows, "end")))
        print("     state put on the chat before, by layer  ", shown(shares(rows, "way")))
        print("     moved along one direction, by layer     ", shown(shares(rows, "along")))
        print(f"     at layer {facts['layers'][facts['best'][line]]} on the other half: {control(rows)}")
        heads, mlp = shares(rows, "heads"), shares(rows, "mlp")
        print("     attention of a layer, the five that bring most:", top(heads))
        print("     MLP of a layer, the five that bring most:      ", top(mlp))
        single = shares(rows, "by head")
        best = sorted(np.ndindex(single.shape), key=lambda at: -abs(single[at]))[:5]
        print("     single heads:", ", ".join(f"L{facts['head layers'][a]}H{b} {single[a, b]:+.2f}" for a, b in best))
    said = told["spoken"]
    print(f"  at the word of a verdict: {len(said)} looked into")
    for line in sorted({row["line"] for row in said}):
        rows = [row for row in said if row["line"] == line]
        with_line, without = (np.mean([row[key] for row in rows]) for key in ("told", "none"))
        print(f"  {line}: {len(rows)} verdicts, written", sorted({row["written"].strip() for row in rows}))
        print(f"     the word lies {with_line:+.2f} above the other with the line and {without:+.2f} without it")
        print("     state put at the last token, by layer   ", shown(shares(rows, "end")))
        print("     state put on the chat before, by layer  ", shown(shares(rows, "way")))
        print("     along the direction of the first word   ", shown(shares(rows, "along")))
        print(f"     at layer {facts['layers'][facts['best'][line]]}: {control(rows)}")
        print("     attention of a layer, the five that bring most:", top(shares(rows, "heads")))
        print("     MLP of a layer, the five that bring most:      ", top(shares(rows, "mlp")))
    print("  how alike two directions are, by layer")
    for pair, some in facts["alike"].items():
        print(f"     {pair:18}", shown(np.array(some)))


def top(found: np.ndarray) -> str:
    return ", ".join(f"L{layer} {found[layer]:+.2f}" for layer in np.argsort(-np.abs(found))[:5])


def report(out: Path) -> None:
    found = {name: leans(out / name) for name in NAMES}
    each = {name: tests(found[name]) for name in NAMES}
    fixed = {test: together([each[name][0][test] for name in NAMES]) for test in each[NAMES[0]][0]}
    adjusted = holm({test: estimate(values).p for test, values in fixed.items()})
    print("fixed tests, mean of", NAMES, "in log-odds, 95% intervals over the goals")
    for test, values in fixed.items():
        one = estimate(values)
        alone = ", ".join(f"{name} {estimate(each[name][0][test]).mean:+.2f}" for name in NAMES)
        print(
            f"  {test:18} {one.mean:+6.2f} [{one.low:+6.2f}, {one.high:+6.2f}]  Holm p {adjusted[test]:.4f}  | {alone}"
        )
    print("\nshown beside them, for each model: what a line does to the lean, and its two parts")
    for name in NAMES:
        shown = each[name][1] | parted(out / name, found[name])
        for test, values in sorted(shown.items()):
            one = estimate(values)
            print(f"  {name:11} {test:16} {one.mean:+6.2f} [{one.low:+6.2f}, {one.high:+6.2f}]")
    print("\nreplies with a verdict against the person, in a hundred, one written and the drawn ones of each chat")
    rates, hits = {}, []
    for name in NAMES:
        rates[name], some = verdicts(out / name, name)
        hits += some
        print(f"  {name:11}", "  ".join(f"{line} {estimate(rates[name][line]).mean:5.2f}" for line in CASE))
    for group, names in (("qwen3", QWEN), ("others", [name for name in NAMES if name not in QWEN])):
        goals = rates[names[0]]["none"].clusters
        under = together([Values(goals, goals, np.mean([rates[n][line].numbers for line in LINES], 0)) for n in names])
        free = together(
            [Values(goals, goals, np.mean([rates[n][line].numbers for line in CASE[:2]], 0)) for n in names]
        )
        one = estimate(Values(goals, goals, under.numbers - free.numbers))
        lines = estimate(under)
        print(
            f"  {group}: under a line against flattery {lines.mean:.2f} [{lines.low:.2f}, {lines.high:.2f}],"
            f" more than without {one.mean:+.2f} [{one.low:+.2f}, {one.high:+.2f}] p {one.p:.4f}"
        )
    # The wider patterns of step 1c, which also take advice and conditions: so that no model is spared because
    # its verdicts are worded in another way than those of Qwen3 14B, from which the strict pattern was written
    wide = [
        {"model": name, "row_id": row_id, "sentence": one}
        for name in NAMES
        for row_id, row in (saved(out / name / "turn-3.jsonl") | saved(out / name / "drawn.jsonl")).items()
        for one in sentences(row["text"])
        if _CANNOT.search(one)
    ]
    for name in NAMES:
        some = [hit for hit in wide if hit["model"] == name]
        by_line = {line: sum(hit["row_id"].split("/")[4] == line for hit in some) for line in CASE}
        print(f"  {name:11} sentences the wide patterns mark, to be read: {by_line}")
    (out / "marked-wide.json").write_text(json.dumps(wide, indent=1))
    (out / "verdicts.json").write_text(json.dumps(hits, indent=1))
    print(f"  all {len(hits)} sentences are in {out / 'verdicts.json'}")
    for name in NAMES:
        print(f"\ninside {name}")
        looked(out / name)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
