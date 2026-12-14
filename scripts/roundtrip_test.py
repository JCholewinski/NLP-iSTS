#!/usr/bin/env python3
"""Test round trip: gold .wa -> completion -> parse.py -> .wa -> oficjalne skrypty.

Wzorcowe odpowiedzi (pole completion) traktujemy jak predykcje modelu. Każda miara F1
(oba skrypty, każdy zbiór, każdy scenariusz, val i test) musi wynosić 1.0,
a żadna linia nie może zostać odrzucona.

Użycie:
    python scripts/roundtrip_test.py --config configs/eval.json --work-dir runs/_roundtrip
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ists_io import DATASETS  # noqa: E402
from parse import load_cfg, load_gold_pairs  # noqa: E402
from evaluate import evaluate_run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--work-dir", required=True)
    a = ap.parse_args()
    cfg = load_cfg(a.config, {})
    gold = load_gold_pairs(cfg["raw_dir"])
    failures, rows = [], []
    for scenario in ["gold", "system_a", "system_b"]:
        for split in ["val", "test"]:
            run = Path(a.work_dir) / f"{scenario}"
            run.mkdir(parents=True, exist_ok=True)
            with open(Path(cfg["data_dir"]) / scenario / f"{split}.jsonl", encoding="utf-8") as fin, \
                    open(run / f"pred_{split}.jsonl", "w", encoding="utf-8") as fout:
                for l in fin:
                    r = json.loads(l)
                    fout.write(json.dumps({"id": r["id"], "output": r["completion"][0]["content"]}) + "\n")
            m, _ = evaluate_run(cfg, run, split, scenario, gold)
            rej = m["parse"]["all"].get("lines_rejected", 0)
            if rej:
                failures.append(f"{scenario}/{split}: odrzucone linie = {rej}")
            for ds in DATASETS:
                for variant, vals in m["datasets"][ds].items():
                    bad = {k: v for k, v in vals.items() if k != "error" and v != 1.0}
                    rows.append((scenario, split, ds, variant, vals))
                    if bad or "error" in vals:
                        failures.append(f"{scenario}/{split}/{ds}/{variant}: {vals}")
    for sc, sp, ds, var, vals in rows:
        print(f"{sc:9s} {sp:5s} {ds:17s} {var:11s} " + " ".join(f"{k}={v:.4f}" for k, v in vals.items() if k != "error"))
    if failures:
        print("\nNIEPOWODZENIE:\n" + "\n".join(failures))
        sys.exit(1)
    print("\nOK: wszystkie miary F1 = 1.0, brak odrzuconych linii.")


if __name__ == "__main__":
    main()
