"""Ładowanie tokenizera i modeli dla trzech metod: full, lora, qlora."""

import os

import torch
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from ists.config import Hyperparams, RunConfig


def compute_dtype() -> torch.dtype:
    """bf16 na GPU; fp32 na CPU (tylko lokalne testy)."""
    return torch.bfloat16 if torch.cuda.is_available() else torch.float32


def load_tokenizer(model_path: str):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:  # np. Llama 3 nie ma tokenu paddingu
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def lora_config(hp: Hyperparams) -> LoraConfig:
    return LoraConfig(
        r=hp.lora_rank,
        lora_alpha=hp.lora_alpha,
        lora_dropout=hp.lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )


def _quantization_config() -> BitsAndBytesConfig:
    """QLoRA: model bazowy w 4 bitach (NF4, podwójna kwantyzacja)."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )


def _device_map() -> str | None:
    """Jeden proces: "auto" rozkłada model na wszystkie widoczne GPU (np. 32B na kilku A100).

    Przy kilku procesach (torchrun + FSDP) model rozkłada FSDP, więc device_map musi być pusty.
    """
    distributed = int(os.environ.get("WORLD_SIZE", 1)) > 1
    return "auto" if torch.cuda.is_available() and not distributed else None


def _load_causal_lm(path, **kwargs):
    """AutoModelForCausalLM.from_pretrained bez kerneli z Hugging Face Hub.

    Transformers 5 domyślnie podmienia warstwy na kernele pobierane z Hubu, a joby na klastrze
    działają bez internetu (HF_HUB_OFFLINE=1). Zostajemy przy standardowych kernelach PyTorcha.
    """
    return AutoModelForCausalLM.from_pretrained(path, use_kernels=False, **kwargs)


def load_model_for_training(model_path: str, method: str):
    """Model bazowy do treningu.

    full:  wagi w fp32, bo FSDP trzyma z nich kopię główną, a liczy w bf16.
    lora:  wagi w bf16; adaptery dodaje SFTTrainer (peft_config).
    qlora: wagi w 4 bitach; adaptery jak w lora.
    """
    return _load_causal_lm(
        model_path,
        dtype=torch.float32 if method == "full" else compute_dtype(),
        quantization_config=_quantization_config() if method == "qlora" else None,
        device_map=_device_map(),
    )


def load_model_for_inference(run: RunConfig):
    """Wytrenowany model z run.model_dir, gotowy do generowania."""
    if run.method == "full":
        model = _load_causal_lm(run.model_dir, dtype=compute_dtype(), device_map=_device_map())
    else:
        base = _load_causal_lm(
            run.model_path,
            dtype=compute_dtype(),
            quantization_config=_quantization_config() if run.method == "qlora" else None,
            device_map=_device_map(),
        )
        model = PeftModel.from_pretrained(base, run.model_dir)
        if run.method == "lora":
            # Scalenie adaptera przyspiesza generowanie. Przy QLoRA tego nie robimy:
            # scalanie z 4-bitowymi wagami zmieniłoby model względem treningu.
            model = model.merge_and_unload()
    model.eval()
    return model
