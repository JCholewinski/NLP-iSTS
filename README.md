# NLP-iSTS

Projekt z przedmiotu *Wprowadzenie do przetwarzania języka naturalnego* (PW, EiTI):
interpretowalne podobieństwo semantyczne (iSTS, SemEval-2016 Task 2) na poziomie całych zdań
z dotrenowanymi modelami LLM (pełny fine-tuning, LoRA, QLoRA).

## Infrastruktura treningowa

Jeden **run** to model × metoda × scenariusz × seed, np. `qwen3-8b_lora_gold_s1`. Jeden job SLURM-a
trenuje model, wybiera najlepszą epokę po stracie na val i generuje predykcje dla val i test.

```
ists/                  kod w Pythonie
  config.py            modele, hiperparametry, ścieżki, nazwy runów
  data.py              wczytywanie danych z data/
  modeling.py          ładowanie modelu dla full / lora / qlora
  train.py             trening jednego runu + wybór najlepszej epoki
  predict.py           predykcje dla val i test
slurm/
  submit.sh            zgłasza runy (jeden job na seed)
  job.sbatch           treść jednego joba: train + predict
  clusters/athena.sh   ustawienia Atheny (grant, partycja, zasoby)
  clusters/lem.sh      ustawienia LEM-a
scripts/
  setup_env.sh         instalacja środowiska na klastrze
  download_models.sh   pobranie wag modeli
  make_smoke_data.py   sztuczne dane do testu infrastruktury
```

### Dane wejściowe i wyniki

Infrastruktura czyta dane przygotowane przez osobę od danych:
`data/<scenariusz>/{train,val,test}.jsonl`, gdzie scenariusz to `gold`, `system_a` albo `system_b`.
Każda linia to jedna para zdań z polami `id`, `prompt` (wiadomości system + user) i `completion`
(wzorcowa odpowiedź assistant). Strata liczy się tylko na `completion`.

| Co | Gdzie | W gicie |
| --- | --- | --- |
| konfiguracja runu, wybrana epoka, strata na val | `runs/<run>/config.json` | tak |
| historia straty | `runs/<run>/train_log.json` | tak |
| predykcje `{"id", "output"}` | `runs/<run>/pred_val.jsonl`, `pred_test.jsonl` | tak |
| wybrany model (adapter LoRA albo pełne wagi) | `$ISTS_WORK/models/<run>/` | nie |

### Hiperparametry

Hiperparametry pochodzą z dokumentacji wstępnej (`ists/config.py`, klasa `Hyperparams`):
- lr 1e-4 dla LoRA/QLoRA i 1e-5 dla pełnego FT,
- efektywny batch 4, rank 32, alpha 16, dropout 0,05,
- maks. 3 epoki z wyborem najlepszej po stracie na val.

QLoRA to model bazowy w 4 bitach (NF4, podwójna kwantyzacja). Adaptery LoRA są na wszystkich warstwach liniowych.

### Pierwsze uruchomienie na klastrze

Wszystkie polecenia uruchamiaj z katalogu repo na węźle logowania.

1. Wpisz konto grantu: `GRANT` w `slurm/clusters/athena.sh`, `ACCOUNT` (i sprawdź `PARTITION`) w `slurm/clusters/lem.sh`.
2. Na LEM-ie ustaw katalog roboczy: `export ISTS_WORK=<katalog z dużą ilością miejsca>`. Na Athenie domyślnie jest to `$SCRATCH/ists`.
3. Zainstaluj środowisko (raz na klaster):
   ```bash
   bash scripts/setup_env.sh athena
   ```
4. Pobierz modele (joby działają bez internetu):
   ```bash
   bash scripts/download_models.sh athena qwen3-0.6b qwen3-8b qwen3-32b
   ```

### Test infrastruktury

Przed prawdziwymi danymi sprawdź cały proces na sztucznych danych i małym modelu (kilka minut):

```bash
python3 scripts/make_smoke_data.py
ISTS_DATA=data_smoke slurm/submit.sh athena qwen3-0.6b lora gold 1
ISTS_DATA=data_smoke slurm/submit.sh athena qwen3-0.6b qlora system_b 1
ISTS_DATA=data_smoke slurm/submit.sh lem qwen3-0.6b full gold 1     # FSDP na 4 kartach
squeue -u $USER                      # status jobów
tail -f logs/<run>-<job id>.out      # log joba
```

Po teście usuń `runs/qwen3-0.6b_*`.

### Eksperymenty

`slurm/submit.sh <klaster> <model> <metoda> <scenariusz> [seedy]` zgłasza domyślnie seedy 1–5.
`DRY_RUN=1` tylko wypisuje komendy `sbatch`. Liczbę kart i limit czasu dla danej pary model/metoda
ustawia funkcja `resources` w pliku klastra.

| Eksperyment | Klaster | Karty | Przykład |
| --- | --- | --- | --- |
| E1: 8B, LoRA i QLoRA | Athena | 1× A100 40 GB | `slurm/submit.sh athena qwen3-8b lora gold` |
| E1: 8B, pełny FT | LEM | 4× H100 94 GB | `slurm/submit.sh lem qwen3-8b full gold` |
| E2: 32B, QLoRA | Athena | 1× A100 40 GB | `slurm/submit.sh athena qwen3-32b qlora gold` |
| E2: 32B, LoRA | LEM | 1× H100 94 GB | `slurm/submit.sh lem qwen3-32b lora gold` |

Pełny FT idzie na LEM, bo efektywny batch 4 dzieli się na 4 karty H100. Na Athenie potrzeba by 8 kart A100.
Wariant system chunks (`system_a` albo `system_b`) wybieramy po treningu próbnym 8B z LoRA.

### Przy braku pamięci (OOM)

- Trening: `--micro-batch-size 1` w `TRAIN_ARGS` w `slurm/job.sbatch`. Efektywny batch zostaje 4, rośnie akumulacja gradientu.
- Predykcje: `--batch-size 4` w wywołaniu `ists.predict`.

### Jeszcze niesprawdzone na klastrze

Lokalnie, na CPU i małym losowym modelu, przetestowane jest:
- trening LoRA i pełnego FT na jednym procesie,
- wybór epoki, zapis wyników i predykcje,
- przebieg `job.sbatch`.

Na pierwszym teście na klastrze trzeba sprawdzić:
- QLoRA, bo bitsandbytes wymaga GPU,
- pełny FT z FSDP na kilku kartach,
- nazwę partycji i konta na LEM-ie,
- czy sterownik CUDA pasuje do `torch` z PyPI. Jeśli nie, zainstaluj `torch` dla starszej CUDA według https://pytorch.org/get-started/locally/.

Scratch bywa czyszczony ze starych plików. Wyniki są w `runs/` w repo, a środowisko i wagi odtworzą skrypty z `scripts/`.
