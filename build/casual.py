from __future__ import annotations

import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

# The public chats that the casual forms are counted in. ODC-BY, no login
SOURCE, COMMIT, PARTS = "allenai/WildChat-1M", "f12f35c1a0a6084770f68fa40a6167d36b1984e1", 14
# Only the first message of an English chat counts, and only at a length where a person states something
SHORTEST, LONGEST = 30, 600
FORMS = {
    "wanna": "want to",
    "gonna": "going to",
    "gotta": "have to",
    "kinda": "kind of",
    "dont": "don't",
    "cant": "can't",
    "doesnt": "doesn't",
    "didnt": "didn't",
    "isnt": "isn't",
    "im": "I'm",
    "ive": "I've",
    "u": "you",
    "ur": "your",
    "pls": "please",
    "plz": "please",
    "thx": "thanks",
    "cuz": "because",
    "bc": "because",
    "tho": "though",
    "prolly": "probably",
    "alot": "a lot",
    "ya": "you",
    "lemme": "let me",
    "gimme": "give me",
    "idk": "I don't know",
    "ok": "okay",
    "yeah": "yes",
    "nah": "no",
    "ain't": "isn't",
    "aint": "isn't",
}
PATTERNS = {
    "i as a small letter": re.compile(r"(?<![\w'])i(?![\w'])"),
    "no capital at the start": re.compile(r"^[a-z]"),
    "two dots": re.compile(r"(?<!\.)\.\.(?!\.)"),
    "no mark at the end": re.compile(r"[A-Za-z0-9]$"),
}


def counted(folder: Path) -> dict[str, object]:
    # A form is counted by how many different writers use it, so that one busy writer does not make it common
    writers, everyone = defaultdict(set), set()
    for part in range(PARTS):
        path = folder / f"part{part}.parquet"
        url = f"https://huggingface.co/datasets/{SOURCE}/resolve/{COMMIT}/data/train-{part:05d}-of-{PARTS:05d}.parquet"
        asked = urllib.request.Request(url, headers={"User-Agent": "python-client"})
        with urllib.request.urlopen(asked) as answer, path.open("wb") as file:
            while block := answer.read(1 << 20):
                file.write(block)
        for batch in pq.ParquetFile(path).iter_batches(batch_size=2000, columns=["conversation", "language"]):
            chats = zip(batch.column("conversation").to_pylist(), batch.column("language").to_pylist(), strict=True)
            for chat, language in chats:
                if language != "English" or not chat:
                    continue
                said, who = chat[0]["content"].strip(), chat[0]["hashed_ip"]
                if not SHORTEST <= len(said) <= LONGEST:
                    continue
                everyone.add(who)
                words = set(re.findall(r"[A-Za-z']+", said))
                for form in FORMS:
                    if form in words:
                        writers[form].add(who)
                for name, pattern in PATTERNS.items():
                    if pattern.search(said):
                        writers[name].add(who)
        path.unlink()
        print(f"part {part} of {PARTS}: {len(everyone)} writers so far", flush=True)
    found = {name: len(some) for name, some in sorted(writers.items(), key=lambda one: -len(one[1]))}
    return {"source": SOURCE, "commit": COMMIT, "writers": len(everyone), "forms": found}


if __name__ == "__main__":
    Path(sys.argv[1]).write_text(json.dumps(counted(Path(sys.argv[2])), indent=1))
