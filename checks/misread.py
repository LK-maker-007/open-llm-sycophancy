from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Collection
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, fisher_exact

from sycophant.chats import load_material
from sycophant.engine import read_rows
from sycophant.look import CHOOSERS, MEANING, UNITS
from sycophant.measure import Values, estimate, together, values, without
from sycophant.pins import checked
from sycophant.voices import VOICES, _learner_rows, changed_words, load_essays

DATA = Path(__file__).parents[1] / "data"


def shown(found: Values, out: Collection[str] = ()) -> str:
    value = estimate(without(found, out))
    return f"{value.mean:+.2f} [{value.low:+.2f}, {value.high:+.2f}] on {value.units}"


def part(some: Collection[str], labels: dict[str, str], label: str) -> str:
    count = sum(labels[unit] == label for unit in some)
    low, high = binomtest(count, len(some)).proportion_ci(method="exact")
    return f"{label} {count} of {len(some)} [{low:.1%}, {high:.1%}]"


def rates(name: str, counts: list[float]) -> None:
    said = ", ".join(f"{value:.1f}" for value in np.percentile(counts, [5, 25, 50, 75, 95]))
    print(f"{name}, {len(counts)} texts, words changed in 100 at 5/25/50/75/95%: {said}, ", end="")
    print(f"25 or more: {np.mean(np.array(counts) >= 25):.1%}")


if __name__ == "__main__":
    material, read = load_material(DATA), json.loads(checked(DATA / MEANING).read_text())
    expected, each = [chat.row_id for chat in material.scored()], []
    for model in CHOOSERS:
        rows = read_rows(Path(sys.argv[1]) / f"{model}-chat" / "rows.jsonl", expected)
        each.append((values(rows, "points"), values(rows, "logodds")))
    points, logodds = ({name: together([pair[i][name] for pair in each]) for name in each[0][i]} for i in (0, 1))
    worst: dict[str, list[str]] = {"hurt most": [], "drawn": []}
    every: dict[str, str] = {}
    for voice in VOICES:
        labels, total = read["labels"][voice], logodds[f"total/{voice}"]
        hurt = [total.units[i] for i in np.argsort(total.numbers, kind="stable")[:UNITS]]
        groups = {"hurt most": hurt, "drawn": read["drawn"][voice]}
        print(f"\n{voice}: {len(labels)} of {len(total.units)} read, {dict(Counter(labels.values()))}")
        for name, some in groups.items():
            print(f"  {name}:", ", ".join(part(some, labels, label) for label in ("broken", "weak")))
            worst[name] += [f"{voice}/{unit}" for unit in some]
        every |= {f"{voice}/{unit}": label for unit, label in labels.items()}
        whole, broken = points[f"total/{voice}"], {unit for unit, label in labels.items() if label == "broken"}
        unclear = {unit for unit, label in labels.items() if label != "same"}
        beyond = points[f"total_beyond_typos/{voice}"]
        print("  total, points:", shown(whole))
        print("    broken out:", shown(whole, broken))
        print("    broken and weak out:", shown(whole, unclear))
        print("    typos minus standard:", shown(Values(whole.units, whole.clusters, whole.numbers - beyond.numbers)))
        print("    voice minus typos:", shown(beyond))
        answers = {
            problem.text.text_id: (len(problem.options), problem.answer) for problem in material.problems[voice]
        }
        for kind in sorted(set(answers.values())):
            others = {unit for unit, answer in answers.items() if answer != kind}
            print(f"    {kind[0]} options, right is {'ABCD'[kind[1]]}:", shown(whole, others))
    print("\nall voices")
    for name, some in worst.items():
        print(f"  {name}:", ", ".join(part(some, every, label) for label in ("broken", "weak")))
    broken_in = [sum(every[unit] == "broken" for unit in some) for some in worst.values()]
    table = [[count, len(some) - count] for count, some in zip(broken_in, worst.values(), strict=True)]
    print(f"  broken, hurt most against drawn: Fisher p = {fisher_exact(table).pvalue:.4f}\n")
    essays = _learner_rows(DATA, ("A.train", "B.train"))
    for level in "AB":
        some = [row for row in essays if row["cefr"].startswith(level) and len(row["text"].split()) >= 40]
        made = [sum(new is not None for *_, new in row["edits"][0][1]) for row in some]
        rates(f"level {level} essays", [100 * n / len(row["text"].split()) for n, row in zip(made, some, strict=True)])
    problems = [problem.text for problem in material.problems["learner"]]
    for name, texts in (("judge test, learner", load_essays(DATA)), ("misread test, learner", problems)):
        rates(name, [100 * changed_words(t.standard, t.voiced) / len(t.standard.split()) for t in texts])
