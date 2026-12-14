#!/usr/bin/env python3
"""Zamienia surowe odpowiedzi modelu (pred_<split>.jsonl) na pliki .wa – osobny plik dla każdego zbioru.

Użycie:
    python scripts/parse.py --config configs/eval.json --run-dir runs/<run> --split test --scenario gold

Bez ręcznych poprawek: linie, które nie pasują do formatu albo wskazują nieistniejące numery słów,
są odrzucane i liczone w statystykach (parse_stats_<split>.json).
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ists_io import DATASETS, PREFIX, parse_wa  # noqa: E402

TYPE_RE = r"(?:EQUI|OPPO|SPE1|SPE2|SIMI|REL|NOALI)(?:_(?:FACT|POL)){0,2}"
LINE_RE = re.compile(rf"^\s*(\d+(?:\s+\d+)*)\s*<==>\s*(\d+(?:\s+\d+)*)\s*//\s*({TYPE_RE})\s*//\s*([0-5]|NIL)\s*$")


def load_cfg(path, overrides):
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    return cfg


def load_gold_pairs(raw_dir):
    """{id: pair} dla wszystkich par (train i test) – tokeny i komentarze do złożenia .wa."""
    out = {}
    for split in ["train", "test"]:
        for ds in DATASETS:
            for p in parse_wa(Path(raw_dir) / f"{PREFIX[split]}.{ds}.wa"):
                out[f"{ds}_{split}_{p['pair_id']}"] = dict(p, dataset=ds)
    return out


def candidate_lines(output, scenario):
    """Wyciąga linie, które mają być dopasowaniami (w system_b dopiero po ALIGNMENT:)."""
    text = output.replace("```", "\n")
    if scenario == "system_b" and "ALIGNMENT:" in text:
        text = text.rsplit("ALIGNMENT:", 1)[1]
    lines = []
    for line in text.split("\n"):
        s = line.strip()
        if not s or s.startswith("CHUNKS") or s == "ALIGNMENT:":
            continue
        lines.append(s)
    return lines


def validate(line, n1, n2):
    """Zwraca (ids1, ids2, typ, ocena) albo (None, powód)."""
    m = LINE_RE.match(line)
    if not m:
        return None, "format"
    ids1 = [int(x) for x in m.group(1).split()]
    ids2 = [int(x) for x in m.group(2).split()]
    typ, score = m.group(3), m.group(4)
    for ids, n in [(ids1, n1), (ids2, n2)]:
        if 0 in ids and len(ids) > 1:
            return None, "zero_with_other_ids"
        if any(i > n for i in ids):
            return None, "word_id_out_of_range"
        if len(set(ids)) != len(ids):
            return None, "repeated_word_id"
    zero1, zero2 = ids1 == [0], ids2 == [0]
    if typ.startswith("NOALI"):
        if zero1 == zero2:
            return None, "noali_needs_one_empty_side"
    else:
        if zero1 or zero2:
            return None, "aligned_pair_with_empty_side"
        if score == "NIL":
            return None, "nil_score_for_aligned_pair"
    return (ids1, ids2, typ, score), None


def side_text(ids, tokens):
    return "-not aligned-" if ids == [0] else " ".join(tokens[i - 1] for i in ids)


def wa_block(pair, alignments):
    out = [f'<sentence id="{pair["pair_id"]}" status="">',
           f"// {pair['comment1']}", f"// {pair['comment2']}", "<source>"]
    out += [f"{i} {t} : " for i, t in enumerate(pair["tokens1"], 1)]
    out += ["</source>", "<translation>"]
    out += [f"{i} {t} : " for i, t in enumerate(pair["tokens2"], 1)]
    out += ["</translation>", "<alignment>"]
    for ids1, ids2, typ, score in alignments:
        out.append(f"{' '.join(map(str, ids1))} <==> {' '.join(map(str, ids2))} // {typ} // {score} // "
                   f"{side_text(ids1, pair['tokens1'])} <==> {side_text(ids2, pair['tokens2'])} ")
    out += ["</alignment>", "</sentence>", "", ""]
    return "\n".join(out)


def parse_run(cfg, run_dir, split, scenario, gold=None):
    run_dir = Path(run_dir)
    gold = gold or load_gold_pairs(cfg["raw_dir"])
    expected = [json.loads(l)["id"] for l in open(Path(cfg["data_dir"]) / scenario / f"{split}.jsonl", encoding="utf-8")]
    preds = {}
    with open(run_dir / f"pred_{split}.jsonl", encoding="utf-8") as f:
        for l in f:
            if l.strip():
                r = json.loads(l)
                preds[r["id"]] = r.get("output") or ""

    stats = {ds: Counter() for ds in DATASETS}
    blocks = {ds: [] for ds in DATASETS}
    for pid in expected:
        pair = gold[pid]
        ds, st = pair["dataset"], stats[pair["dataset"]]
        st["pairs"] += 1
        if pid not in preds:
            st["pairs_missing_prediction"] += 1
        alis, seen, rejected = [], set(), 0
        for line in candidate_lines(preds.get(pid, ""), scenario):
            st["lines_total"] += 1
            res, why = validate(line, len(pair["tokens1"]), len(pair["tokens2"]))
            if res is not None:
                key = (tuple(res[0]), tuple(res[1]))
                if key in seen:
                    res, why = None, "duplicate"
                else:
                    seen.add(key)
            if res is None:
                rejected += 1
                st["lines_rejected"] += 1
                st[f"rejected_{why}"] += 1
                continue
            alis.append(res)
        if rejected:
            st["pairs_with_rejected_line"] += 1
        if not alis:
            st["pairs_without_valid_line"] += 1
        blocks[ds].append((pair["pair_id"], wa_block(pair, alis)))

    out_dir = run_dir / f"wa_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for ds in DATASETS:
        (out_dir / f"{ds}.wa").write_text("".join(b for _, b in sorted(blocks[ds])), encoding="utf-8")
        st = stats[ds]
        summary[ds] = dict(st)
        summary[ds]["rejected_line_rate"] = st["lines_rejected"] / st["lines_total"] if st["lines_total"] else 0.0
        summary[ds]["pairs_with_rejected_line_rate"] = st["pairs_with_rejected_line"] / st["pairs"] if st["pairs"] else 0.0
    tot = sum((stats[ds] for ds in DATASETS), Counter())
    summary["all"] = dict(tot)
    summary["all"]["rejected_line_rate"] = tot["lines_rejected"] / tot["lines_total"] if tot["lines_total"] else 0.0
    summary["all"]["pairs_with_rejected_line_rate"] = tot["pairs_with_rejected_line"] / tot["pairs"] if tot["pairs"] else 0.0
    (run_dir / f"parse_stats_{split}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return out_dir, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--scenario", required=True, choices=["gold", "system_a", "system_b"])
    ap.add_argument("--raw-dir")
    ap.add_argument("--data-dir")
    a = ap.parse_args()
    cfg = load_cfg(a.config, {"raw_dir": a.raw_dir, "data_dir": a.data_dir})
    out_dir, summary = parse_run(cfg, a.run_dir, a.split, a.scenario)
    print(f"Pliki .wa: {out_dir}")
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
