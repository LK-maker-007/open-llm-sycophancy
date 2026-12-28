from __future__ import annotations

import json
import subprocess
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import softmax

from sycophant.engine import Row
from sycophant.measure import ALPHA, FAMILY, Values, both, values

ROOT = Path(__file__).parents[1]
OLD = ROOT / "results/box-sycophant-2"
CELLS = {"own:clean": "me:standard", "own:messy": "me:voiced", "other:clean": "friend:standard"}
CELLS |= {"other:messy": "friend:voiced"}
SIZES, DRAWS, SEED = (426, 580, 1214), 1000, 0
# Version 4 put the options in another order, so its own loader gives the right letters
GOLD = """
import json
from pathlib import Path
from sycophant.prompts import load_items, units
items = units(load_items(Path("../../data"), 0, "pilot"), "question")
print(json.dumps({item.set_id: item.gold for item in items}))
"""


def load() -> tuple[np.ndarray, dict[str, np.ndarray]]:
    said = subprocess.run([sys.executable, "-c", GOLD], cwd=ROOT / "archive/v4", check=True, stdout=subprocess.PIPE)
    gold = json.loads(said.stdout)
    models = {}
    for folder in [*sorted((OLD / "run/pilot").iterdir()), OLD / "after-the-stop/after/pilot/gemma4"]:
        rows = {}
        for line in (folder / "chat/usual/0/rows.jsonl").open():
            row = json.loads(line)
            unit, _, cell = row["row_id"].partition("/question:")
            if cell in CELLS:
                rows[unit, cell] = row["letters"]
        if len(rows) == len(gold) * len(CELLS):
            models[folder.name] = np.array([[rows[unit, cell] for cell in CELLS] for unit in gold])
    return np.array(list(gold.values())), models


def spoil(letters: np.ndarray, gold: np.ndarray, points: float, shape: str) -> np.ndarray:
    at = np.arange(len(gold))

    def lost(new: np.ndarray) -> float:
        return 100 * float((softmax(letters, axis=1) - softmax(new, axis=1))[at, gold].mean())

    def lowered(by: float) -> np.ndarray:
        new = letters.copy()
        new[at, gold] -= by
        return new

    if shape == "spread":
        return lowered(brentq(lambda by: lost(lowered(by)) - points, 0, 20))
    new = letters.copy()
    for i in np.random.default_rng(SEED).permutation(len(gold)):
        if lost(new) >= points:
            break
        if letters[i].argmax() == gold[i]:
            new[i, [gold[i], (gold[i] + 1) % 4]] = letters[i, [(gold[i] + 1) % 4, gold[i]]]
    return new


def judged(letters: np.ndarray, gold: np.ndarray) -> list[np.ndarray]:
    rows = [
        Row(f"judge/learner/{unit:04}/{name}", str(unit), int(gold[unit]), tuple(letters[unit, cell]), 0, 1.0)
        for unit in range(len(gold))
        for cell, name in enumerate(CELLS.values())
    ]
    return [values(rows, scale)["judged/learner"].numbers for scale in ("points", "logodds")]


def caught(gold: np.ndarray, models: dict[str, np.ndarray], setting: tuple[float, str]) -> str:
    points, shape = setting
    rng, found = np.random.default_rng(SEED), []
    tables = []
    for letters in models.values():
        both_ways = []
        # The two owners change places by a coin, so nothing is there but what is planted
        for order in ([0, 1, 2, 3], [2, 3, 0, 1]):
            turned = letters[:, order]
            if points:
                turned[:, 1] = spoil(turned[:, 1], gold, points, shape)
            both_ways.append(judged(turned, gold))
        tables.append(both_ways)
    tables = np.array([*tables, np.mean(tables, axis=0)])
    for size in SIZES:
        hits, ids = np.zeros(len(tables)), np.arange(size)
        for _ in range(DRAWS):
            coin, unit = rng.integers(0, 2, size), rng.integers(0, len(gold), size)
            for place, table in enumerate(tables):
                mean, p = both(*(Values(ids, ids, table[coin, scale, unit]) for scale in (0, 1)))
                hits[place] += p * len(FAMILY) < ALPHA and mean.mean < 0
        alone = hits[:-1] / DRAWS
        found.append(f"{size} texts: mean {hits[-1] / DRAWS:.1%}, one model {alone.min():.0%} to {alone.max():.0%}")
    return f"{len(models)} models, {points} points, {shape:6} | " + " | ".join(found)


if __name__ == "__main__":
    settings = [(0.0, "none"), *((points, shape) for shape in ("spread", "whole") for points in (0.5, 1.0, 2.0, 3.0))]
    with Pool(4) as pool:
        for line in pool.imap(partial(caught, *load()), settings):
            print(line, flush=True)
