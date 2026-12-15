#!/usr/bin/env python3
"""Statystyki długości (prompt + completion) w tokenach – podstawa do max_seq_length.

Użycie (dokładnie, tokenizerem Qwen3 z szablonem czatu):
    python scripts/length_stats.py --data-dir data --tokenizer Qwen/Qwen3-8B --out data/length_stats.json

Bez --tokenizer (albo gdy transformers nie jest zainstalowany) liczy przybliżenie:
każda cyfra, słowo i grupa znaków interpunkcyjnych = 1 token, plus narzut szablonu czatu.
"""
import argparse
import json
import re
import statistics
from pathlib import Path

APPROX_RE = re.compile(r"\d|[A-Za-z]+|[^\w\s]+")


def approx_len(messages, overhead):
    return sum(len(APPROX_RE.findall(m["content"])) + overhead for m in messages)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--tokenizer", help="np. Qwen/Qwen3-8B; bez tego – przybliżenie")
    ap.add_argument("--template-overhead", type=int, default=5, help="tokeny szablonu na wiadomość (przybliżenie)")
    ap.add_argument("--out")
    a = ap.parse_args()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    def lengths(rec):
        if tok is None:
            p = approx_len(rec["prompt"], a.template_overhead)
            c = approx_len(rec["completion"], a.template_overhead)
            return p, c
        full = tok.apply_chat_template(rec["prompt"] + rec["completion"], tokenize=True)
        prompt = tok.apply_chat_template(rec["prompt"], tokenize=True, add_generation_prompt=True)
        return len(prompt), len(full) - len(prompt)

    result = {"method": f"tokenizer {a.tokenizer}" if tok else "approximation", "scenarios": {}}
    for sc_dir in sorted(p for p in Path(a.data_dir).iterdir() if p.is_dir()):
        res = {}
        for f in sorted(sc_dir.glob("*.jsonl")):
            P, C, T = [], [], []
            for line in open(f, encoding="utf-8"):
                p, c = lengths(json.loads(line))
                P.append(p); C.append(c); T.append(p + c)
            res[f.stem] = {name: {"mean": round(statistics.mean(v), 1), "max": max(v),
                                  "p99": sorted(v)[int(0.99 * (len(v) - 1))]}
                           for name, v in [("prompt", P), ("completion", C), ("total", T)]}
        result["scenarios"][sc_dir.name] = res
    text = json.dumps(result, indent=2)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
