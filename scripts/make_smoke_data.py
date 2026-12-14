"""Sztuczne dane w docelowym formacie, do testu infrastruktury przed dostarczeniem prawdziwych danych.

Użycie:
    python scripts/make_smoke_data.py            # zapisuje do data_smoke/
    export ISTS_DATA=data_smoke                  # train/predict czytają wtedy te dane

Pary są trywialne (zdanie 2 to zdanie 1 z jednym podmienionym słowem), a każde słowo to osobny chunk.
Służą wyłącznie do sprawdzenia, że trening, wybór epoki i predykcje działają od początku do końca.
"""

import json
import random
from pathlib import Path

SENTENCES = [
    "a man is playing a guitar",
    "two dogs run across the field",
    "the woman slices an onion",
    "a child rides a red bike",
    "police arrest three suspects in Warsaw",
    "the train leaves the station at noon",
    "a cat sleeps on the sofa",
    "students write an exam in the hall",
]
REPLACEMENTS = ["boy", "small", "quickly", "big", "old", "green", "car", "house"]
SYSTEM_PROMPT = "SMOKE TEST: align the chunks of Sentence 1 and Sentence 2."
SPLIT_SIZES = {"train": 24, "val": 8, "test": 8}


def make_pair(rng: random.Random) -> tuple[list[str], list[str], list[str]]:
    """Zwraca (słowa zdania 1, słowa zdania 2, linie dopasowań)."""
    words1 = rng.choice(SENTENCES).split()
    words2 = list(words1)
    changed = rng.randrange(len(words2))
    words2[changed] = rng.choice(REPLACEMENTS)
    lines = [
        f"{i} <==> {i} // {'SIMI // 3' if i - 1 == changed else 'EQUI // 5'}"
        for i in range(1, len(words1) + 1)
    ]
    return words1, words2, lines


def numbered(words: list[str], brackets: bool) -> str:
    tokens = [f"{i}:{w}" for i, w in enumerate(words, start=1)]
    return " ".join(f"[ {t} ]" for t in tokens) if brackets else " ".join(tokens)


def chunk_ids(words: list[str]) -> str:
    return " ".join(f"[ {i} ]" for i in range(1, len(words) + 1))


def make_record(scenario: str, split: str, pair_id: int, rng: random.Random) -> dict:
    words1, words2, lines = make_pair(rng)
    brackets = scenario == "gold"
    user = f"Sentence 1: {numbered(words1, brackets)}\nSentence 2: {numbered(words2, brackets)}"
    answer = "\n".join(lines)
    if scenario == "system_b":
        answer = f"CHUNKS 1: {chunk_ids(words1)}\nCHUNKS 2: {chunk_ids(words2)}\nALIGNMENT:\n{answer}"
    return {
        "id": f"smoke_{split}_{pair_id}",
        "dataset": "smoke",
        "split": split,
        "pair_id": pair_id,
        "scenario": scenario,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        "completion": [{"role": "assistant", "content": answer}],
    }


def main(out_dir: Path = Path("data_smoke")) -> None:
    for scenario in ("gold", "system_a", "system_b"):
        rng = random.Random(0)  # te same pary we wszystkich scenariuszach
        (out_dir / scenario).mkdir(parents=True, exist_ok=True)
        for split, size in SPLIT_SIZES.items():
            with open(out_dir / scenario / f"{split}.jsonl", "w") as f:
                for pair_id in range(1, size + 1):
                    f.write(json.dumps(make_record(scenario, split, pair_id, rng)) + "\n")
    print(f"Zapisano sztuczne dane w {out_dir}/")


if __name__ == "__main__":
    main()
