# NLP-iSTS

Projekt z przedmiotu *Wprowadzenie do przetwarzania języka naturalnego* (PW, EiTI):
interpretowalne podobieństwo semantyczne (iSTS, SemEval-2016 Task 2) na poziomie całych zdań
z dotrenowanymi modelami LLM (pełny fine-tuning, LoRA, QLoRA). Obliczenia: klaster Athena (PLGrid).

## Struktura repo

```
raw/                    oryginalne dane SemEval-2016
data/                   dane treningowe: <scenariusz>/{train,val,test}.jsonl
prompts/                prompty systemowe dla gold, system_a, system_b
eval/                   oficjalne skrypty ewaluacyjne (Perl)
configs/                parametry budowy danych i ewaluacji
ists/                   trening i predykcje
  config.py             modele, hiperparametry, ścieżki, nazwy runów
  data.py               wczytywanie data/
  modeling.py           ładowanie modelu dla full / lora / qlora
  train.py              trening jednego runu + wybór najlepszej epoki
  predict.py            predykcje dla val i test
scripts/
  setup_env.sh          instalacja środowiska na klastrze
  download_models.sh    pobranie wag modeli
  build_data.py         budowa data/ z raw/
  parse.py, evaluate.py predykcje → .wa → F1 oficjalnymi skryptami
  roundtrip_test.py     test parsera i ewaluacji (musi dać F1 = 1,0)
  length_stats.py       długości przykładów w tokenach
  show_results.py       tabela wyników wszystkich runów
slurm/
  submit.sh             zgłasza runy (jeden job na seed)
  job.sbatch            jeden job: trening → predykcje → ewaluacja
  clusters/athena.sh    ustawienia Atheny (grant, partycja, zasoby)
  clusters/lem.sh       ustawienia LEM-a (zapasowo)
docs/dane.md            budowa danych, decyzje dotyczące etykiet, kontrole, parser
runs/<run>/             wyniki runów (w gicie)
```

## Uruchomienie na Athenie

Wszystkie polecenia uruchamiaj z katalogu repo na węźle logowania (`ssh <login>@athena.cyfronet.pl`).

### 1. Przygotowanie (raz)

1. Wpisz nazwę grantu w `GRANT` w `slurm/clusters/athena.sh`.
2. Zainstaluj środowisko w `$SCRATCH/ists/env`:
   ```bash
   bash scripts/setup_env.sh athena
   ```
3. Pobierz modele. Joby działają bez internetu, więc wagi muszą być wcześniej w `$SCRATCH/ists/hf`:
   ```bash
   bash scripts/download_models.sh athena qwen3-0.6b qwen3-8b qwen3-32b
   ```

### 2. Test infrastruktury

Trzy krótkie runy małego modelu na prawdziwych danych sprawdzają LoRA, QLoRA i pełny FT na kilku kartach,
a także predykcje i ewaluację:

```bash
slurm/submit.sh athena qwen3-0.6b lora gold 1
slurm/submit.sh athena qwen3-0.6b qlora system_b 1
slurm/submit.sh athena qwen3-0.6b full gold 1
squeue -u $USER                            # status jobów
tail -f logs/<run>-<job id>.out            # log joba
$SCRATCH/ists/env/bin/python scripts/show_results.py qwen3-0.6b
rm -rf runs/qwen3-0.6b_*                   # po teście
```

### 3. Wybór wariantu system chunks

8B z LoRA w obu wariantach, po 5 seedów. Wygrywa wariant z wyższym średnim F1 Typ+Score **na val**.
Jeden seed nie wystarcza: w pilocie różnica na val wyniosła ok. 0,01. Wyników na teście nie bierzemy pod uwagę przy wyborze.

```bash
slurm/submit.sh athena qwen3-8b lora system_a
slurm/submit.sh athena qwen3-8b lora system_b
$SCRATCH/ists/env/bin/python scripts/show_results.py qwen3-8b_lora_system
```

### 4. Eksperymenty

`slurm/submit.sh <klaster> <model> <metoda> <scenariusz> [seedy]` zgłasza domyślnie seedy 1–5.
`DRY_RUN=1` tylko wypisuje komendy `sbatch`.

```bash
SYS=system_b   # wariant wybrany w kroku 3

# E1: Qwen3-8B (30 jobów)
for SC in gold $SYS; do
    slurm/submit.sh athena qwen3-8b lora  $SC
    slurm/submit.sh athena qwen3-8b qlora $SC
    slurm/submit.sh athena qwen3-8b full  $SC
done

# E2: Qwen3-32B (20 jobów)
for SC in gold $SYS; do
    slurm/submit.sh athena qwen3-32b lora  $SC
    slurm/submit.sh athena qwen3-32b qlora $SC
done
```

Runy z kroku 3 nie trenują się drugi raz: job widzi gotowy model i predykcje,
więc tylko przelicza metryki. E3, czyli druga rodzina modeli, działa tak samo z `llama3.1-8b` albo `mistral-7b`
(najpierw `download_models.sh`, Llama wymaga `hf auth login`).

### 5. Wyniki

```bash
$SCRATCH/ists/env/bin/python scripts/show_results.py
git add runs/ && git commit -m "Wyniki E1" && git push
```

## Jak działa jeden run

Run to model × metoda × scenariusz × seed, np. `qwen3-8b_lora_gold_s1`. Jeden job (`slurm/job.sbatch`) robi trzy etapy:

1. **Trening** (`ists/train.py`): maks. 3 epoki, strata na val po każdej. Zostaje model z najlepszej epoki.
2. **Predykcje** (`ists/predict.py`): dekodowanie zachłanne dla val i test.
3. **Ewaluacja** (`scripts/evaluate.py`): parsowanie odpowiedzi do .wa i F1 oficjalnymi skryptami, z karą i bez kary.

Ponowne zgłoszenie tego samego runu pomija skończone etapy. Pomaga to, gdy job padnie, np. na predykcjach.

| Plik | Zawartość | W gicie |
| --- | --- | --- |
| `runs/<run>/config.json` | konfiguracja, najlepsza epoka, strata na val, czas, karty | tak |
| `runs/<run>/train_log.json` | historia straty | tak |
| `runs/<run>/pred_{val,test}.jsonl` | surowe odpowiedzi modelu `{"id", "output"}` | tak |
| `runs/<run>/metrics_val.json`, `metrics.json` | F1 Ali / Type / Score / Typ+Score dla każdego zbioru i średnio | tak |
| `runs/<run>/parse_stats_{val,test}.json` | odsetek odrzuconych linii i powody | tak |
| `$SCRATCH/ists/models/<run>/` | wybrany model (adapter LoRA albo pełne wagi) | nie |

## Hiperparametry

Hiperparametry pochodzą z dokumentacji wstępnej (`ists/config.py`, klasa `Hyperparams`):
- lr 1e-4 dla LoRA/QLoRA i 1e-5 dla pełnego FT,
- efektywny batch 4, rank 32, alpha 16, dropout 0,05,
- maks. 3 epoki,
- `max_length` 2048, `max_new_tokens` 512.

QLoRA to model bazowy w 4 bitach (NF4, podwójna kwantyzacja). Adaptery są na wszystkich warstwach liniowych.
Qwen3 ma wyłączony tryb myślenia w treningu i predykcjach.

## Zasoby na Athenie

Athena ma tylko A100 40 GB (8 na węzeł), więc większe runy dostają kilka kart.
Ustawia to funkcja `resources` w `slurm/clusters/athena.sh`.

| Model i metoda | Karty | Limit czasu | Uwagi |
| --- | --- | --- | --- |
| 8B, LoRA / QLoRA | 1 | 4 h | LoRA: zmierzone ok. 1 h |
| 8B, pełny FT | 4 | 24 h | FSDP, stan treningu (~128 GB) w RAM-ie węzła |
| 32B, LoRA | 4 | 24 h | wagi w bf16 (64 GB) rozłożone na karty |
| 32B, QLoRA | 1 | 24 h | |

Przy braku pamięci:
- **w treningu:** dopisz `--micro-batch-size 1` do `TRAIN_ARGS` w `slurm/job.sbatch` (efektywny batch zostaje 4);
- **w predykcjach:** dopisz `--batch-size 4` do wywołania `ists.predict`.

## Co jest sprawdzone na Athenie

- LoRA, QLoRA i pełny FT (FSDP na 4 kartach) na Qwen3-0.6B, razem z predykcjami i ewaluacją,
- Qwen3-8B z LoRA.

Niesprawdzone są jeszcze: Qwen3-8B z QLoRA i z pełnym FT oraz Qwen3-32B (pamięć i czas).
Dla pełnego FT 8B i dla 32B najpierw zgłoś po jednym seedzie.

## Dwa warianty F1 Typ+Score

`penalty` daje wyższe wyniki niż `no_penalty` i to nie jest błąd. Skrypt `evalF1_penalty.pl` nie karze za
pomylenie typu w dwóch przypadkach (EQUI z SIMI/SPE przy ocenie co najmniej 4 oraz SPE/SIMI/REL przy ocenach poniżej 3),
a `evalF1_no_penalty.pl` karze zawsze. Porównuj tylko wyniki z tego samego wariantu.

Scratch bywa czyszczony ze starych plików. Wyniki są w `runs/` w repo, a środowisko i wagi odtworzą skrypty z `scripts/`.

## Dane i ewaluacja

Budowa danych, decyzje dotyczące etykiet, kontrole, test round trip i działanie parsera: [docs/dane.md](docs/dane.md).
