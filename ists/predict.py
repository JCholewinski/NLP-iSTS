"""Predykcje wytrenowanego modelu (dekodowanie zachłanne) dla val i test.

Przykład:
    python -m ists.predict --run qwen3-8b_lora_gold_s1

Wynik: runs/<run>/pred_val.jsonl i pred_test.jsonl, jedna linia na parę zdań:
    {"id": "headlines_test_14", "output": "<surowy tekst wygenerowany przez model>"}
Parsowanie odpowiedzi do .wa i ewaluację robi osoba od danych.
"""

import argparse
import json
import re

import torch

from ists.config import CHAT_TEMPLATE_KWARGS, RUNS_DIR, RunConfig
from ists.data import load_split
from ists.modeling import load_model_for_inference, load_tokenizer

# Gdyby model mimo wszystko wygenerował blok myślenia (Qwen3), usuwamy go z odpowiedzi.
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run", required=True, help="nazwa runu, np. qwen3-8b_lora_gold_s1")
    parser.add_argument("--splits", nargs="+", default=["val", "test"])
    parser.add_argument("--batch-size", type=int, default=16, help="zmniejsz przy braku pamięci")
    return parser.parse_args()


def load_run(name: str) -> RunConfig:
    with open(RUNS_DIR / name / "config.json") as f:
        return RunConfig.from_dict(json.load(f)["run"])


@torch.no_grad()
def generate(model, tokenizer, prompts: list[list[dict]], max_new_tokens: int, batch_size: int) -> list[str]:
    """Zwraca odpowiedzi modelu w tej samej kolejności co prompty."""
    tokenizer.padding_side = "left"  # przy generowaniu padding musi być z lewej strony
    texts = [
        tokenizer.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True, **CHAT_TEMPLATE_KWARGS
        )
        for prompt in prompts
    ]
    # Najdłuższe najpierw: mniej paddingu w batchach, a ewentualny brak pamięci wychodzi od razu.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]), reverse=True)
    outputs = [""] * len(texts)
    for start in range(0, len(order), batch_size):
        batch = order[start : start + batch_size]
        inputs = tokenizer(
            [texts[i] for i in batch], return_tensors="pt", padding=True, add_special_tokens=False
        ).to(model.device)
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        answers = tokenizer.batch_decode(
            generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for i, answer in zip(batch, answers):
            outputs[i] = THINK_BLOCK.sub("", answer).strip()
        print(f"  {min(start + batch_size, len(order))}/{len(order)}", flush=True)
    return outputs


def main() -> None:
    args = parse_args()
    run = load_run(args.run)
    tokenizer = load_tokenizer(run.model_dir)  # tokenizer zapisany razem z modelem
    model = load_model_for_inference(run)

    for split in args.splits:
        records = load_split(run.data_dir, run.scenario, split)
        print(f"[{run.name}] predykcje {split}: {len(records)} par", flush=True)
        outputs = generate(
            model,
            tokenizer,
            [r["prompt"] for r in records],
            run.hyperparams.max_new_tokens,
            args.batch_size,
        )
        path = run.run_dir / f"pred_{split}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for record, output in zip(records, outputs):
                f.write(json.dumps({"id": record["id"], "output": output}, ensure_ascii=False) + "\n")
        print(f"[{run.name}] zapisano {path}", flush=True)


if __name__ == "__main__":
    main()
