#!/usr/bin/env python3
"""Ewaluacja jednego uruchomienia: predykcje -> .wa (parse.py) -> oficjalne skrypty -> metrics.json.

Użycie:
    python scripts/evaluate.py --config configs/eval.json --run-dir runs/<run> --split test --scenario gold

Liczy F1 Ali / Type / Score / Typ+Score w dwóch wariantach (evalF1_no_penalty.pl – oficjalny skrypt
SemEval-2016, evalF1_penalty.pl – wariant z arkusza summary_v5.3.xlsx) dla każdego zbioru i średnio.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ists_io import DATASETS, PREFIX  # noqa: E402
from parse import load_cfg, parse_run, load_gold_pairs  # noqa: E402

METRIC_RE = re.compile(r"F1 (Ali|Type|Score|Typ\+Sco)\s+([0-9.]+)")
NAMES = {"Ali": "f1_ali", "Type": "f1_type", "Score": "f1_score", "Typ+Sco": "f1_type_score"}


def gold_reference(cfg, split, ds, ids, out_path):
    """Plik wzorcowy: dla test oryginalny .wa, dla val bloki wybranych par z treningowego .wa."""
    if split == "test":
        return Path(cfg["raw_dir"]) / f"{PREFIX['test']}.{ds}.wa"
    text = (Path(cfg["raw_dir"]) / f"{PREFIX['train']}.{ds}.wa").read_text(encoding="utf-8")
    keep = {int(i.rsplit("_", 1)[1]) for i in ids if i.startswith(ds + "_")}
    blocks = re.findall(r'<sentence id="(\d+)".*?</sentence>', text, re.S)
    full = re.findall(r'<sentence id="\d+".*?</sentence>', text, re.S)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n\n".join(b for i, b in zip(blocks, full) if int(i) in keep) + "\n", encoding="utf-8")
    return out_path


def run_script(cfg, script, gold, system):
    proc = subprocess.run([cfg["perl"], str(Path(cfg["eval_dir"]) / script), str(gold), str(system)],
                          capture_output=True, text=True)
    vals = {NAMES[k]: float(v) for k, v in METRIC_RE.findall(proc.stdout)}
    if len(vals) != 4:   # np. brak jakiegokolwiek dopasowania w całym pliku
        return {n: 0.0 for n in NAMES.values()} | {"error": (proc.stdout + proc.stderr).strip()[-500:]}
    return vals


def evaluate_run(cfg, run_dir, split, scenario, gold_pairs=None):
    run_dir = Path(run_dir)
    wa_dir, parse_stats = parse_run(cfg, run_dir, split, scenario, gold_pairs)
    ids = [json.loads(l)["id"] for l in open(Path(cfg["data_dir"]) / scenario / f"{split}.jsonl", encoding="utf-8")]
    metrics = {"split": split, "scenario": scenario, "datasets": {}, "mean": {}, "parse": parse_stats}
    for ds in DATASETS:
        gold = gold_reference(cfg, split, ds, ids, run_dir / f"gold_{split}" / f"{ds}.wa")
        system = wa_dir / f"{ds}.wa"
        metrics["datasets"][ds] = {variant: run_script(cfg, script, gold, system)
                                   for variant, script in cfg["eval_scripts"].items()}
    for variant in cfg["eval_scripts"]:
        metrics["mean"][variant] = {
            n: sum(metrics["datasets"][ds][variant][n] for ds in DATASETS) / len(DATASETS) for n in NAMES.values()}
    out = run_dir / ("metrics.json" if split == "test" else f"metrics_{split}.json")
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics, out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--scenario", required=True, choices=["gold", "system_a", "system_b"])
    a = ap.parse_args()
    cfg = load_cfg(a.config, {})
    metrics, out = evaluate_run(cfg, a.run_dir, a.split, a.scenario)
    print(f"Zapisano {out}")
    for ds in DATASETS + ["mean"]:
        m = metrics["mean"] if ds == "mean" else metrics["datasets"][ds]
        for v, vals in m.items():
            print(f"{ds:18s} {v:11s} " + "  ".join(f"{k}={vals[k]:.4f}" for k in NAMES.values()))


if __name__ == "__main__":
    main()
