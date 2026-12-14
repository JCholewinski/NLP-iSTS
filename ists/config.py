"""Wspólna konfiguracja: modele, hiperparametry, ścieżki i nazwy runów."""

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

# Dane od osoby przygotowującej dane (format opisany w README).
DATA_DIR = Path(os.environ.get("ISTS_DATA", REPO_ROOT / "data")).resolve()
# Małe wyniki runów (config, log, predykcje) – trafiają do gita.
RUNS_DIR = Path(os.environ.get("ISTS_RUNS", REPO_ROOT / "runs")).resolve()
# Duże pliki (checkpointy, wagi) – poza gitem, na klastrze na scratchu.
WORK_DIR = Path(os.environ.get("ISTS_WORK", REPO_ROOT / "work")).resolve()

# Krótka nazwa modelu -> identyfikator na Hugging Face.
MODELS = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",  # tylko do szybkiego testu infrastruktury
    "qwen3-8b": "Qwen/Qwen3-8B",
    "qwen3-32b": "Qwen/Qwen3-32B",
    "llama3.1-8b": "meta-llama/Llama-3.1-8B-Instruct",
    "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",
}
METHODS = ("full", "lora", "qlora")
SCENARIOS = ("gold", "system_a", "system_b")

# Qwen3 ma tryb "myślenia"; wyłączamy go tak samo w treningu i w inferencji.
# Szablony innych modeli ignorują ten argument.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


@dataclass
class Hyperparams:
    """Hiperparametry z dokumentacji wstępnej (rozdz. 5). Nie przeszukujemy innych wartości."""

    learning_rate: float
    batch_size: int = 4  # efektywny batch, łącznie na wszystkich GPU
    max_epochs: int = 3  # najlepszą epokę wybieramy po stracie na val
    lora_rank: int = 32
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    max_length: int = 2048  # dłuższe przykłady przerywają trening (patrz data.check_lengths)
    max_new_tokens: int = 512  # limit długości odpowiedzi przy inferencji

    @classmethod
    def for_method(cls, method: str) -> "Hyperparams":
        return cls(learning_rate=1e-5 if method == "full" else 1e-4)


@dataclass
class RunConfig:
    """Jeden run = model × metoda × scenariusz × seed."""

    model: str  # krótka nazwa z MODELS albo ścieżka do lokalnego modelu
    method: str
    scenario: str
    seed: int
    hyperparams: Hyperparams = field(default=None)
    data_dir: str = str(DATA_DIR)

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Nieznana metoda {self.method!r}, dostępne: {METHODS}")
        if self.scenario not in SCENARIOS:
            raise ValueError(f"Nieznany scenariusz {self.scenario!r}, dostępne: {SCENARIOS}")
        if self.hyperparams is None:
            self.hyperparams = Hyperparams.for_method(self.method)

    @property
    def model_path(self) -> str:
        """Identyfikator na Hugging Face albo ścieżka lokalna."""
        return MODELS.get(self.model, self.model)

    @property
    def name(self) -> str:
        """Np. qwen3-8b_lora_gold_s1."""
        model_key = self.model if self.model in MODELS else Path(self.model).name
        return f"{model_key}_{self.method}_{self.scenario}_s{self.seed}"

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.name

    @property
    def checkpoint_dir(self) -> Path:
        return WORK_DIR / "checkpoints" / self.name

    @property
    def model_dir(self) -> Path:
        """Wybrany (najlepszy) model: adapter LoRA albo pełne wagi."""
        return WORK_DIR / "models" / self.name

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "RunConfig":
        d = dict(d)
        d["hyperparams"] = Hyperparams(**d["hyperparams"])
        return cls(**d)
