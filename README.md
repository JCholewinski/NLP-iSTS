# iSTS – przygotowanie danych i ewaluacja

Dane treningowe (format prompt/completion dla TRL SFTTrainer), prompty systemowe, parser odpowiedzi modelu
i ewaluacja oficjalnymi skryptami SemEval-2016 Task 2 (iSTS).

## Zawartość

```
raw/                  oryginalne dane SemEval-2016 (train: STSint.input.*, test: STSint.testinput.*)
eval/                 evalF1_no_penalty.pl (oficjalny skrypt 2016), evalF1_penalty.pl, wellformed.pl
configs/
  build_data.json     parametry budowy danych (seed, udział val, normalizacja etykiet)
  eval.json           ścieżki i skrypty ewaluacyjne
prompts/
  system_gold.txt  system_a.txt  system_b.txt
data/
  gold/      train.jsonl  val.jsonl  test.jsonl  sample.jsonl
  system_a/  train.jsonl  val.jsonl  test.jsonl  sample.jsonl
  system_b/  train.jsonl  val.jsonl  test.jsonl  sample.jsonl
  val_ids.txt               identyfikatory par w val
  build_report.json         raport kontroli z budowy danych
  length_stats_approx.json  przybliżone długości w tokenach
scripts/
  ists_io.py          wczytywanie plików .wa i *.chunk.txt (wyrażenia regularne, nie parser XML)
  build_data.py       buduje cały katalog data/
  parse.py            pred_<split>.jsonl -> pliki .wa (osobno dla każdego zbioru)
  evaluate.py         parse.py + oba skrypty evalF1 -> metrics.json
  roundtrip_test.py   test round trip (musi dać F1 = 1.0)
  length_stats.py     długości prompt + completion w tokenach
```

Żaden parametr nie jest wpisany w kod: wszystko jest w `configs/*.json` albo w argumentach linii poleceń.

## Uruchomienie

```bash
python scripts/build_data.py    --config configs/build_data.json
python scripts/roundtrip_test.py --config configs/eval.json --work-dir runs/_roundtrip
python scripts/length_stats.py  --data-dir data --tokenizer Qwen/Qwen3-8B --out data/length_stats.json
python scripts/evaluate.py      --config configs/eval.json --run-dir runs/<run> --split test --scenario gold
```

Wymagania: Python 3.9+, Perl (do skryptów evalF1). `length_stats.py` z `--tokenizer` wymaga `transformers`.

## Format plików JSONL

Jedna linia = jedna para zdań. Pola: `id` (`<zbiór>_<oryginalna część>_<pair_id>`, np. `headlines_train_14`;
nie zmienia się, gdy para trafi do val), `dataset`, `split` (train/val/test), `pair_id`, `scenario`,
`prompt` (wiadomości system + user), `completion` (wiadomość assistant ze wzorcową odpowiedzią).
`test.jsonl` też ma completion (do kontroli; przy inferencji pomijane).

Scenariusze różnią się tylko wiadomościami user i assistant:

| Scenariusz | Wejście (user) | Odpowiedź (assistant) |
|---|---|---|
| gold | `Sentence 1: [ 1:12 ] [ 2:killed ] [ 3:in 4:bus 5:accident ] ...` | same linie dopasowań |
| system_a | `Sentence 1: 1:12 2:killed 3:in 4:bus 5:accident ...` | same linie dopasowań |
| system_b | jak system_a | `CHUNKS 1: [ 1 ] [ 2 ] [ 3 4 5 ] ...`, `CHUNKS 2: ...`, `ALIGNMENT:`, linie dopasowań |

Linia dopasowania: `<numery z S1> <==> <numery z S2> // <TYP> // <OCENA>`, np. `3 4 5 <==> 3 4 5 // SPE1 // 4`.
NOALI: `3 4 <==> 0 // NOALI // NIL` albo `0 <==> 7 // NOALI // NIL`. Kolejność linii jak w gold .wa.

`sample.jsonl` (21 par: 7 pierwszych par treningowych z każdego zbioru) służy do szybkiego testu treningu
i inferencji.

## Podział train/val

10% par treningowych z każdego zbioru osobno, `random.Random(42)` dla każdego zbioru:
headlines 76, images 75, answers-students 33 (razem 184 pary). Pozostaje 1652 pary treningowe,
test ma 1094 pary. Podział jest ten sam we wszystkich scenariuszach i nie zależy od seedu treningu.

## Decyzje dotyczące etykiet

- **Dopiski _FACT i _POL zostają w completion** (22 linie z dopasowaniem, prawie wyłącznie headlines).
  Sprawdziliśmy, że oba skrypty je liczą: po ich usunięciu round trip daje F1 Type = 0,9988 (val headlines)
  i 0,9993 (test headlines) zamiast 1,0. Prompty opisują je jako rzadki, opcjonalny dopisek.
- **Typ ALIC** nie występuje w danych.
- **NOALI zawsze z oceną NIL i bez dopisków.** W gold .wa 79 linii NOALI ma ocenę liczbową
  (66 razy 0, pozostałe 1–5), a 13 ma dopisek _FACT. Skrypty pomijają linie NOALI przy liczeniu F1,
  więc normalizacja nie zmienia wyników (round trip = 1,0).

## Kontrole (data/build_report.json)

- Liczby par zgodne z oczekiwanymi: 756/375, 750/375, 330/344.
- Każdy numer słowa w dopasowaniach istnieje w swoim zdaniu.
- Podział z *.chunk.txt zgadza się z numerami słów z .wa we wszystkich parach poza
  `answers-students_test_252`, gdzie w *.chunk.txt jest sklejone `[is` i `path.` vs `path`;
  te słowa dopasowano automatycznie (difflib). Parser *.chunk.txt jest odporny na usterki w danych:
  słowa poza nawiasami tworzą osobny chunk (pary test 287 i 315 z answers-students),
  a `[` wewnątrz otwartego chunka zaczyna nowy chunk (para train 203 z answers-students).
- Strony dopasowań są sumą całych chunków we wszystkich parach poza `headlines_train_30` (3 linie):
  w gold .wa chunk `as smoke emits` jest rozbity na trzy osobne NOALI. To cecha adnotacji wzorcowej, zostawiona bez zmian.
- Uwaga: para `answers-students_test_252` ma w gold .wa pusty blok `<alignment>`.

## Test round trip

`gold .wa -> completion -> parse.py -> .wa -> evalF1` daje **F1 = 1,0 we wszystkich miarach**
(Ali, Type, Score, Typ+Score), dla obu skryptów, każdego zbioru, każdego scenariusza, val i test,
bez odrzuconych linii.

## Długości (dla max_seq_length)

Przybliżenie (bez tokenizera Qwen3, którego nie było w środowisku): prompt + completion średnio
ok. 820–980 tokenów, maksymalnie ok. 1100 (gold, system_a) i ok. 1400 (system_b). Większość to prompt
systemowy (~700 tokenów). Proponowane: `max_seq_length = 2048`, `max_new_tokens = 512`.
Dokładne liczby: `python scripts/length_stats.py --data-dir data --tokenizer Qwen/Qwen3-8B`.

## Ewaluacja predykcji z infrastruktury

Katalog uruchomienia `runs/<run>/` z plikami `pred_val.jsonl` i `pred_test.jsonl`, linia:
`{"id": "headlines_test_14", "output": "<surowy tekst modelu>"}`.

`evaluate.py` (wywołuje `parse.py`) zapisuje:
- `wa_<split>/<zbiór>.wa` – złożone pliki .wa,
- `parse_stats_<split>.json` – odsetek odrzuconych linii, odsetek par z co najmniej jedną odrzuconą linią,
  brakujące predykcje, powody odrzuceń,
- `metrics.json` (test) / `metrics_val.json` (val) – F1 Ali/Type/Score/Typ+Score dla każdego zbioru
  i średnio, w wariantach `no_penalty` i `penalty` (jak w summary_v5.3.xlsx).

Parser niczego nie poprawia ręcznie. Odrzuca linie niezgodne z formatem, z nieistniejącymi numerami słów,
z `0` obok innych numerów, NOALI bez pustej strony, dopasowania z pustą stroną albo oceną NIL
oraz duplikaty. W system_b czyta linie po `ALIGNMENT:`. Para bez poprawnych linii dostaje pusty `<alignment>`.

`aggregate.py` (średnia ± odchylenie z 5 seedów, testy Welcha i Manna–Whitneya z poprawką Holma) – do zrobienia później.
