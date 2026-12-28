"""Trening jednego runu i wybór najlepszej epoki po stracie na val.

Przykłady:
    python -m ists.train --model qwen3-8b --method lora --scenario gold --seed 1
    torchrun --nproc_per_node 4 -m ists.train --model qwen3-8b --method full --scenario gold --seed 1

Wyniki:
    runs/<run>/config.json      konfiguracja runu, wybrana epoka i strata na val
    runs/<run>/train_log.json   pełna historia straty
    $ISTS_WORK/models/<run>/    wybrany model (adapter LoRA albo pełne wagi) + tokenizer
"""

import argparse
import json
import os
import shutil
import subprocess
import time

import torch
from transformers import set_seed
from trl import SFTConfig, SFTTrainer

from ists.config import METHODS, REPO_ROOT, SCENARIOS, RunConfig
from ists.data import check_lengths, load_split, to_sft_dataset
from ists.modeling import load_model_for_training, load_tokenizer, lora_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="nazwa z config.MODELS albo ścieżka")
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--scenario", required=True, choices=SCENARIOS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--micro-batch-size",
        type=int,
        help="przykłady na GPU w jednym kroku; zmniejsz przy braku pamięci (efektywny batch zostaje 4)",
    )
    parser.add_argument(
        "--fsdp-cpu-offload",
        action="store_true",
        help="pełny FT: trzyma wagi, gradienty i stan optymalizatora w RAM-ie (8B na 4× A100 40 GB)",
    )
    parser.add_argument("--epochs", type=int, help="nadpisuje max_epochs, tylko do szybkich testów")
    return parser.parse_args()


def batch_layout(batch_size: int, world_size: int, micro_batch_size: int | None) -> tuple[int, int]:
    """Rozkłada efektywny batch na (przykłady na GPU w kroku, kroki akumulacji gradientu)."""
    micro = micro_batch_size or max(1, batch_size // world_size)
    per_step = micro * world_size
    if batch_size % per_step:
        raise ValueError(
            f"Efektywnego batcha {batch_size} nie da się rozłożyć na {world_size} GPU × {micro}. "
            "Zmień liczbę GPU albo --micro-batch-size."
        )
    return micro, batch_size // per_step


def make_sft_config(
    run: RunConfig, world_size: int, micro_batch_size: int | None, fsdp_cpu_offload: bool
) -> SFTConfig:
    hp = run.hyperparams
    micro, grad_accum = batch_layout(hp.batch_size, world_size, micro_batch_size)
    use_fsdp = run.method == "full" and world_size > 1
    fsdp_config = {
        "activation_checkpointing": True,
        "state_dict_type": "FULL_STATE_DICT",  # zapis w zwykłym formacie Hugging Face
        "cpu_offload": fsdp_cpu_offload,
    }
    return SFTConfig(
        output_dir=str(run.checkpoint_dir),
        seed=run.seed,
        learning_rate=hp.learning_rate,
        num_train_epochs=hp.max_epochs,
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=grad_accum,
        max_length=hp.max_length,
        completion_only_loss=True,  # strata tylko na odpowiedzi modelu
        # Po każdej epoce: strata na val i zapis modelu. Najlepszą epokę wybiera select_best_epoch.
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,  # bez stanu optymalizatora: treningu nie wznawiamy
        bf16=torch.cuda.is_available(),
        # Oszczędza pamięć kosztem ~20% czasu. Przy FSDP włącza się go w fsdp_config.
        activation_checkpointing=not use_fsdp,
        activation_checkpointing_kwargs={"use_reentrant": False},
        # Pełny FT na kilku GPU: FSDP dzieli wagi, gradienty i stan optymalizatora między karty.
        fsdp=use_fsdp,
        fsdp_config=fsdp_config if use_fsdp else None,
        logging_steps=10,
        report_to="none",
    )


def init_fsdp_process_group() -> None:
    """Grupa procesów dla FSDP z dwoma backendami: NCCL dla GPU i gloo dla CPU.

    Przy cpu_offload gradienty i wagi leżą w RAM-ie, więc przycinanie gradientów i zapis
    modelu wymieniają dane między procesami na CPU, czego sam NCCL nie obsługuje. Trainer
    tworzy grupę tylko z NCCL i robi to przed konfiguracją FSDP, dlatego zakładamy ją sami
    wcześniej (accelerate wybiera ten sam backend, gdy FSDP konfiguruje się przez nią).
    """
    if not torch.distributed.is_initialized():
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.distributed.init_process_group(backend="cuda:nccl,cpu:gloo")


def select_best_epoch(log_history: list[dict]) -> dict:
    """Zwraca wpis ewaluacji z najmniejszą stratą na val (epoka, krok, strata)."""
    evals = [entry for entry in log_history if "eval_loss" in entry]
    return min(evals, key=lambda entry: entry["eval_loss"])


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def save_outputs(run: RunConfig, trainer: SFTTrainer, tokenizer, results: dict) -> None:
    """Przenosi najlepszy checkpoint do run.model_dir, usuwa resztę i zapisuje config + log."""
    best_checkpoint = run.checkpoint_dir / f"checkpoint-{results['best_step']}"
    if run.model_dir.exists():
        shutil.rmtree(run.model_dir)
    run.model_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(best_checkpoint, run.model_dir)
    tokenizer.save_pretrained(run.model_dir)
    shutil.rmtree(run.checkpoint_dir)  # checkpointy pozostałych epok

    run.run_dir.mkdir(parents=True, exist_ok=True)
    with open(run.run_dir / "config.json", "w") as f:
        json.dump({"run": run.to_dict(), "results": results}, f, indent=2, ensure_ascii=False)
    with open(run.run_dir / "train_log.json", "w") as f:
        json.dump(trainer.state.log_history, f, indent=2)


def main() -> None:
    args = parse_args()
    run = RunConfig(model=args.model, method=args.method, scenario=args.scenario, seed=args.seed)
    if args.epochs:
        run.hyperparams.max_epochs = args.epochs
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    set_seed(run.seed)
    if run.method == "full" and world_size > 1:
        init_fsdp_process_group()

    # SFTConfig tworzymy przed modelem: przy FSDP przygotowuje środowisko rozproszone.
    sft_config = make_sft_config(run, world_size, args.micro_batch_size, args.fsdp_cpu_offload)
    tokenizer = load_tokenizer(run.model_path)
    train_records = load_split(run.scenario, "train")
    val_records = load_split(run.scenario, "val")
    longest = check_lengths(train_records + val_records, tokenizer, run.hyperparams.max_length)
    print(f"[{run.name}] train: {len(train_records)}, val: {len(val_records)}, "
          f"najdłuższy przykład: {longest} tokenów, GPU: {world_size}", flush=True)

    trainer = SFTTrainer(
        model=load_model_for_training(run.model_path, run.method),
        args=sft_config,
        train_dataset=to_sft_dataset(train_records),
        eval_dataset=to_sft_dataset(val_records),
        processing_class=tokenizer,
        peft_config=None if run.method == "full" else lora_config(run.hyperparams),
    )
    start = time.time()
    trainer.train()

    if trainer.is_world_process_zero():
        best = select_best_epoch(trainer.state.log_history)
        results = {
            "best_epoch": round(best["epoch"]),
            "best_step": best["step"],
            "best_eval_loss": best["eval_loss"],
            "eval_loss_per_epoch": [
                e["eval_loss"] for e in trainer.state.log_history if "eval_loss" in e
            ],
            "train_minutes": round((time.time() - start) / 60, 1),
            "n_gpus": max(world_size, torch.cuda.device_count()),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "longest_example_tokens": longest,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "git_commit": git_commit(),
        }
        save_outputs(run, trainer, tokenizer, results)
        print(f"[{run.name}] najlepsza epoka {results['best_epoch']}, "
              f"val loss {results['best_eval_loss']:.4f}, model: {run.model_dir}", flush=True)


if __name__ == "__main__":
    main()
