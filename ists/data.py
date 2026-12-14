"""Wczytywanie danych w formacie uzgodnionym z osobą od danych.

Plik data/<scenariusz>/<split>.jsonl, jedna para zdań na linię:
    {"id": ..., "dataset": ..., "prompt": [system, user], "completion": [assistant], ...}
"""

import json
from pathlib import Path

from datasets import Dataset

from ists.config import CHAT_TEMPLATE_KWARGS

REQUIRED_KEYS = ("id", "prompt", "completion")


def load_split(data_dir: str | Path, scenario: str, split: str) -> list[dict]:
    """Wczytuje jeden plik JSONL i sprawdza, czy każda linia ma wymagane pola."""
    path = Path(data_dir) / scenario / f"{split}.jsonl"
    records = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [k for k in REQUIRED_KEYS if k not in record]
            if missing:
                raise ValueError(f"{path}:{line_no}: brak pól {missing}")
            records.append(record)
    if not records:
        raise ValueError(f"{path} jest pusty")
    return records


def to_sft_dataset(records: list[dict]) -> Dataset:
    """Zostawia tylko to, czego potrzebuje SFTTrainer.

    Format prompt/completion sprawia, że strata liczy się tylko na odpowiedzi.
    """
    return Dataset.from_list(
        [
            {
                "prompt": r["prompt"],
                "completion": r["completion"],
                "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
            }
            for r in records
        ]
    )


def check_lengths(records: list[dict], tokenizer, max_length: int) -> int:
    """Zwraca najdłuższy przykład w tokenach; przerywa, jeśli któryś zostałby obcięty.

    SFTTrainer obcina za długie przykłady po cichu, a obcięta odpowiedź uczy złego formatu.
    """
    longest_id, longest = None, 0
    for r in records:
        n_tokens = len(
            tokenizer.apply_chat_template(
                r["prompt"] + r["completion"], tokenize=True, **CHAT_TEMPLATE_KWARGS
            )["input_ids"]
        )
        if n_tokens > longest:
            longest_id, longest = r["id"], n_tokens
    if longest > max_length:
        raise ValueError(
            f"Przykład {longest_id} ma {longest} tokenów, a max_length = {max_length}. "
            "Zwiększ Hyperparams.max_length."
        )
    return longest
