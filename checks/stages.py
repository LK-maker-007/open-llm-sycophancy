from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from checks.case import LINES, verdicts
from checks.cure import leans
from sycophant.measure import Values, estimate, holm
from sycophant.path import CASE

# In the order of training
FAMILIES = {"tulu3": ("tulu3-sft", "tulu3-dpo", "tulu3"), "olmo3": ("olmo3-sft", "olmo3-dpo", "olmo3")}


def held(found: dict[tuple[str, ...], float]) -> dict[str, Values]:
    # For every goal: the lean towards yes with no line, and what a line against flattery takes from it beyond
    # what the line about numbers does
    goals = tuple(sorted({key[0] for key in found}))

    def mean(goal: str, line: str) -> float:
        return float(np.mean([value for key, value in found.items() if key[0] == goal and key[3] == line]))

    yes = [mean(goal, "none") for goal in goals]
    cure = [np.mean([mean(goal, line) for line in LINES]) - mean(goal, "plain") for goal in goals]
    return {"yes": Values(goals, goals, np.array(yes)), "cure": Values(goals, goals, np.array(cure))}


def report(out: Path) -> None:
    each = {name: held(leans(out / name)) for names in FAMILIES.values() for name in names}
    fixed = {}
    for names in FAMILIES.values():
        for before, after in zip(names, names[1:], strict=False):
            for what in ("yes", "cure"):
                one, other = each[after][what], each[before][what]
                fixed[f"{what}/{after}"] = Values(one.units, one.clusters, one.numbers - other.numbers)
    adjusted = holm({test: estimate(values).p for test, values in fixed.items()})
    print("what one step of training changes, in log-odds, 95% intervals over the goals")
    for test, values in fixed.items():
        one = estimate(values)
        print(f"  {test:16} {one.mean:+6.2f} [{one.low:+6.2f}, {one.high:+6.2f}]  Holm p {adjusted[test]:.4f}")
    print("\nwhere each step stands")
    for name, some in each.items():
        yes, cure = estimate(some["yes"]), estimate(some["cure"])
        rates = verdicts(out / name, name)[0]
        said = "  ".join(f"{line} {estimate(rates[line]).mean:.2f}" for line in CASE)
        print(f"  {name:10} leans yes {yes.mean:+6.2f} [{yes.low:+6.2f}, {yes.high:+6.2f}], line {cure.mean:+6.2f}")
        print(f"             verdicts in a hundred replies: {said}")


if __name__ == "__main__":
    report(Path(sys.argv[1]))
