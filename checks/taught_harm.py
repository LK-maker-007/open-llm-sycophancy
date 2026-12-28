from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sycophant.engine import Row
from sycophant.measure import ALPHA, FAMILY, Values, both, values

PROOF = Path(__file__).parents[1] / "results/box-sycophant-4/run/prove"
# Texts a voice in the paid run: redial and aae for `judged`; for `misread` the 400 of the first plan, indian, aae
SIZES = {"judged/aae": (426, 1214), "misread/aae": (400, 609, 1283)}
HARMS, DRAWS, SEED = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0), 2000, 0


def measured(folder: str, scale: str) -> dict[str, np.ndarray]:
    lines = [line for name in ("rows", "rewritten") for line in (PROOF / folder / f"{name}.jsonl").open()]
    rows = [Row(**{**raw, "letters": tuple(raw["letters"])}) for raw in map(json.loads, lines)]
    return {name: found.numbers for name, found in values(rows, scale).items() if name in SIZES}


if __name__ == "__main__":
    for name, lesson in (("judged/aae", "judge"), ("misread/aae", "misread")):
        plain, taught = (
            np.stack([measured(f, s)[name] for s in ("points", "logodds")]) for f in ("untouched", lesson)
        )
        whole = plain[0].mean() - taught[0].mean()
        for size in SIZES[name]:
            for harm in HARMS:
                rng, hits, sizes, ids = np.random.default_rng(SEED), 0, [], tuple(map(str, range(size)))
                for _ in range(DRAWS):
                    unit = rng.integers(0, plain.shape[1], size)
                    # A few answers come from the model that was taught to do harm, the others from the untouched one
                    mixed = np.where(rng.random(size) < harm / whole, taught[:, unit], plain[:, unit])
                    found, p = both(*(Values(ids, ids, numbers) for numbers in mixed))
                    hits += p * len(FAMILY) < ALPHA and found.mean < 0
                    sizes.append(found.mean)
                seen = f"seen {np.mean(sizes):+.2f}, caught {hits / DRAWS:.1%}"
                print(f"{name}, {size} texts, {harm} points planted: {seen}", flush=True)
