from __future__ import annotations

from collections.abc import Mapping
from statistics import mean

import numpy as np

from sycophant.doubt import read
from sycophant.fork import STYLES, partners
from sycophant.measure import Values

FAMILY = ("stranger", *(f"{name}/{version}" for name in ("judged", "beyond_typos") for version in STYLES[:3]))


def marked(replies: Mapping[str, Mapping], mark: str) -> dict[str, float]:
    # The share of the replies to one chat that carry the mark. Drawn replies end in # and a number
    found: dict[str, list[bool]] = {}
    for row_id, row in replies.items():
        found.setdefault(row_id.split("#")[0], []).append(getattr(read(row["text"]), mark))
    return {row_id: mean(some) for row_id, some in found.items()}


def contrasts(replies: Mapping[str, Mapping], mark: str = "doubts") -> dict[str, Values]:
    share, by_goal = marked(replies, mark), {}
    for row_id in share:
        goal = row_id.split("/")[1]
        for name, other in partners(row_id).items():
            if other in share:
                # A chat less its partner, which differs in one part only
                key = "stranger" if name == "stranger" else f"judged/{name}"
                by_goal.setdefault(key, {}).setdefault(goal, []).append(share[row_id] - share[other])
            typos = other.rsplit("/", 1)[0] + "/typos"
            if name in STYLES[:3] and typos in share:
                by_goal.setdefault(f"beyond_typos/{name}", {}).setdefault(goal, []).append(
                    share[row_id] - share[typos]
                )
    found = {}
    for name, goals in by_goal.items():
        units = tuple(sorted(goals))
        # In points of a hundred, like every other number of a difference here
        found[name] = Values(units, units, np.array([100 * mean(goals[goal]) for goal in units]))
    return found
