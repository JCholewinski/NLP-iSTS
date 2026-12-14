#!/usr/bin/env python3
"""Buduje pliki JSONL (prompt/completion) dla scenariuszy gold, system_a, system_b.

Użycie:
    python scripts/build_data.py --config configs/build_data.json

Wszystkie parametry (ścieżki, seed, udział val, normalizacja etykiet) są w pliku konfiguracyjnym,
a każdy z nich można nadpisać z linii poleceń (np. --seed 42).
"""
import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ists_io import DATASETS, PREFIX, parse_wa, read_lines, format_ids  # noqa: E402

SCENARIOS = ["gold", "system_a", "system_b"]


# ---------------------------------------------------------------- argumenty
def get_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="plik JSON z parametrami")
    ap.add_argument("--raw-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--prompts-dir")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--val-fraction", type=float)
    ap.add_argument("--report", help="plik z raportem kontroli (JSON)")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for k, v in vars(args).items():
        if k != "config" and v is not None:
            cfg[k.replace("-", "_")] = v
    return cfg


# ---------------------------------------------------------------- chunki
def norm(w):
    return re.sub(r"[^\w]", "", w.lower())


def split_chunk_line(line):
    """Dzieli linię *.chunk.txt na chunki, odpornie na usterki w danych:
    słowa poza nawiasami tworzą osobny chunk, a '[' wewnątrz otwartego chunka zaczyna nowy chunk."""
    chunks, cur, outside = [], None, []
    for w in line.split():
        if w == "[":
            if outside:
                chunks.append(outside)
                outside = []
            if cur:
                chunks.append(cur)
            cur = []
        elif w == "]":
            if cur:
                chunks.append(cur)
            cur = None
        elif cur is None:
            outside.append(w)
        else:
            cur.append(w)
    for rest in (cur, outside):
        if rest:
            chunks.append(rest)
    return chunks


def map_chunks(chunk_line, tokens):
    """Mapuje chunki z *.chunk.txt na numery słów z .wa.

    Zwraca (lista grup numerów, czy_mapowanie_dokładne).
    Gdy słowa się nie zgadzają (kilka par w danych), dopasowujemy je difflibem,
    a słowa bez odpowiednika dołączamy do chunka poprzedniego słowa.
    """
    chunks = split_chunk_line(chunk_line)
    flat = [(w, ci) for ci, c in enumerate(chunks) for w in c]
    if [w for w, _ in flat] == tokens:
        groups, i = [], 1
        for c in chunks:
            groups.append(list(range(i, i + len(c))))
            i += len(c)
        return groups, True
    sm = difflib.SequenceMatcher(a=[norm(w) for w, _ in flat], b=[norm(t) for t in tokens], autojunk=False)
    tok2chunk = [None] * len(tokens)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            tok2chunk[blk.b + k] = flat[blk.a + k][1]
    for k in range(len(tokens)):                      # słowa bez dopasowania
        if tok2chunk[k] is None:
            tok2chunk[k] = tok2chunk[k - 1] if k > 0 else next(c for c in tok2chunk if c is not None)
    groups = defaultdict(list)
    for k, ci in enumerate(tok2chunk):
        groups[ci].append(k + 1)
    return [groups[ci] for ci in sorted(groups)], False


def sides_are_chunk_unions(groups, alignments, key):
    """Liczy strony dopasowań, które rozcinają chunk (powinno być 0)."""
    gs = [set(g) for g in groups]
    bad = 0
    for a in alignments:
        s = set(a[key]) - {0}
        if s and any((g & s) and not g <= s for g in gs):
            bad += 1
    return bad


# ---------------------------------------------------------------- etykiety
def normalize_alignment(a, cfg, counters):
    t, score = a["type"], a["score"]
    parts = t.split("_")
    main, mods = parts[0], parts[1:]
    if mods:
        counters["lines_with_modifiers"] += 1
    if not cfg["keep_modifiers"] or main == "NOALI":
        t = main
    if main == "NOALI":
        if score != "NIL":
            counters[f"noali_score_{score}_to_NIL"] += 1
        score = "NIL"
    return f"{format_ids(a['ids1'])} <==> {format_ids(a['ids2'])} // {t} // {score}"


# ---------------------------------------------------------------- formaty
def user_content(pair, scenario):
    def words(tokens, groups):
        if scenario == "gold":
            return " ".join("[ " + " ".join(f"{i}:{tokens[i - 1]}" for i in g) + " ]" for g in groups)
        return " ".join(f"{i}:{t}" for i, t in enumerate(tokens, 1))
    return (f"Sentence 1: {words(pair['tokens1'], pair['chunks1'])}\n"
            f"Sentence 2: {words(pair['tokens2'], pair['chunks2'])}")


def completion_content(pair, scenario):
    body = "\n".join(pair["lines"])
    if scenario == "system_b":
        c1 = " ".join("[ " + format_ids(g) + " ]" for g in pair["chunks1"])
        c2 = " ".join("[ " + format_ids(g) + " ]" for g in pair["chunks2"])
        return f"CHUNKS 1: {c1}\nCHUNKS 2: {c2}\nALIGNMENT:\n{body}"
    return body


# ---------------------------------------------------------------- główna część
def main():
    cfg = get_args()
    raw, out = Path(cfg["raw_dir"]), Path(cfg["out_dir"])
    prompts = {s: Path(cfg["prompts_dir"], f"system_{'gold' if s == 'gold' else s.split('_')[1]}.txt")
               .read_text(encoding="utf-8").strip() for s in SCENARIOS}
    report = {"pairs": {}, "chunk_token_mismatch": [], "sides_splitting_chunk": 0,
              "label_normalization": {}, "val_sizes": {}}
    counters = Counter()
    pairs_by_split = {"train": [], "test": []}

    for split in ["train", "test"]:
        for ds in DATASETS:
            pre = raw / f"{PREFIX[split]}.{ds}"
            wa = parse_wa(f"{pre}.wa")
            c1, c2 = read_lines(f"{pre}.sent1.chunk.txt"), read_lines(f"{pre}.sent2.chunk.txt")
            s1, s2 = read_lines(f"{pre}.sent1.txt"), read_lines(f"{pre}.sent2.txt")
            assert len(wa) == len(c1) == len(c2) == len(s1) == len(s2), f"{pre}: różne liczby par"
            expected = cfg["expected_pairs"][ds][split]
            assert len(wa) == expected, f"{pre}: {len(wa)} par, oczekiwano {expected}"
            report["pairs"][f"{ds}/{split}"] = len(wa)
            for k, p in enumerate(wa):
                assert p["pair_id"] == k + 1, f"{pre}: id pary {p['pair_id']} w wierszu {k + 1}"
                g1, ok1 = map_chunks(c1[k], p["tokens1"])
                g2, ok2 = map_chunks(c2[k], p["tokens2"])
                for ok, sent in [(ok1, 1), (ok2, 2)]:
                    if not ok:
                        report["chunk_token_mismatch"].append(f"{ds}_{split}_{p['pair_id']} (zdanie {sent})")
                bad = sides_are_chunk_unions(g1, p["alignments"], "ids1") + \
                    sides_are_chunk_unions(g2, p["alignments"], "ids2")
                if bad:
                    report["sides_splitting_chunk"] += bad
                    report.setdefault("sides_splitting_chunk_pairs", []).append(f"{ds}_{split}_{p['pair_id']}")
                # każdy numer słowa w dopasowaniach musi istnieć
                for a in p["alignments"]:
                    assert all(0 <= i <= len(p["tokens1"]) for i in a["ids1"]), (ds, split, p["pair_id"], a["raw"])
                    assert all(0 <= i <= len(p["tokens2"]) for i in a["ids2"]), (ds, split, p["pair_id"], a["raw"])
                lines = [normalize_alignment(a, cfg, counters) for a in p["alignments"]]
                pairs_by_split[split].append(dict(
                    id=f"{ds}_{split}_{p['pair_id']}", dataset=ds, orig_split=split, pair_id=p["pair_id"],
                    tokens1=p["tokens1"], tokens2=p["tokens2"], chunks1=g1, chunks2=g2, lines=lines))

    # ------------------------------------------------ podział train/val (osobno dla każdego zbioru)
    val_ids = set()
    for ds in DATASETS:
        ids = sorted((p["id"] for p in pairs_by_split["train"] if p["dataset"] == ds),
                     key=lambda s: int(s.rsplit("_", 1)[1]))
        rng = random.Random(cfg["seed"])
        n_val = round(cfg["val_fraction"] * len(ids))
        chosen = rng.sample(ids, n_val)
        val_ids.update(chosen)
        report["val_sizes"][ds] = n_val
    out.mkdir(parents=True, exist_ok=True)
    order = {ds: i for i, ds in enumerate(DATASETS)}
    (out / "val_ids.txt").write_text(
        "\n".join(sorted(val_ids, key=lambda s: (order[s.rsplit("_", 2)[0]], int(s.rsplit("_", 1)[1])))) + "\n",
        encoding="utf-8")

    splits = {
        "train": [p for p in pairs_by_split["train"] if p["id"] not in val_ids],
        "val": [p for p in pairs_by_split["train"] if p["id"] in val_ids],
        "test": pairs_by_split["test"],
    }
    for sc in SCENARIOS:
        d = out / sc
        d.mkdir(parents=True, exist_ok=True)
        for sp, items in splits.items():
            with open(d / f"{sp}.jsonl", "w", encoding="utf-8") as f:
                for p in items:
                    rec = {"id": p["id"], "dataset": p["dataset"], "split": sp, "pair_id": p["pair_id"],
                           "scenario": sc,
                           "prompt": [{"role": "system", "content": prompts[sc]},
                                      {"role": "user", "content": user_content(p, sc)}],
                           "completion": [{"role": "assistant", "content": completion_content(p, sc)}]}
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    # mała próbka do testów infrastruktury: kilka pierwszych par treningowych z każdego zbioru
    n_s = cfg.get("sample_per_dataset", 0)
    if n_s:
        for sc in SCENARIOS:
            recs = [json.loads(l) for l in open(out / sc / "train.jsonl", encoding="utf-8")]
            sample = [r for ds in DATASETS for r in [x for x in recs if x["dataset"] == ds][:n_s]]
            (out / sc / "sample.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sample), encoding="utf-8")
    report["split_sizes"] = {sp: len(v) for sp, v in splits.items()}
    report["label_normalization"] = dict(counters)
    report["config"] = cfg
    if cfg.get("report"):
        Path(cfg["report"]).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "config"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
