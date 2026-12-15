#!/usr/bin/env python3
"""Tabela wszystkich runów z runs/: F1 Typ+Score (średnia z trzech zbiorów) na val i test.

Użycie:
    python scripts/show_results.py              # wszystkie runy
    python scripts/show_results.py qwen3-8b_lora  # tylko runy, których nazwa zawiera ten tekst

Kolumny: najlepsza epoka, F1 Typ+Score bez kary i z karą (val, test), a na teście odsetek odrzuconych
linii oraz par, w których parser nie znalazł żadnej poprawnej linii.
Średnia ± odchylenie z 5 seedów i testy statystyczne to osobny krok (aggregate.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

RUNS_DIR = Path(__file__).resolve().parent.parent / "runs"


def read_json(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def f1(metrics: dict | None, variant: str) -> str:
    return f"{metrics['mean'][variant]['f1_type_score']:.4f}" if metrics else "-"


def main() -> None:
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    header = ("run", "epoka", "val", "val kara", "test", "test kara", "odrzucone linie", "pary bez dopasowań")
    rows = []
    for run_dir in sorted(RUNS_DIR.glob(f"*{pattern}*")):
        config = read_json(run_dir / "config.json")
        if config is None:
            continue
        val = read_json(run_dir / "metrics_val.json")
        test = read_json(run_dir / "metrics.json")
        parse = test["parse"]["all"] if test else None
        rejected = f"{parse['rejected_line_rate']:.1%}" if parse else "-"
        empty = f"{parse.get('pairs_without_valid_line', 0) / parse['pairs']:.1%}" if parse else "-"
        rows.append((
            run_dir.name,
            str(config["results"]["best_epoch"]),
            f1(val, "no_penalty"),
            f1(val, "penalty"),
            f1(test, "no_penalty"),
            f1(test, "penalty"),
            rejected,
            empty,
        ))
    widths = [max(len(row[i]) for row in rows + [header]) for i in range(len(header))]
    for row in [header] + rows:
        print("  ".join(cell.ljust(width) for cell, width in zip(row, widths)))


if __name__ == "__main__":
    main()
