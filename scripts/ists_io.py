"""Wspólne funkcje: wczytywanie danych iSTS (SemEval-2016 Task 2) i format linii dopasowań.

Plik .wa nie jest poprawnym XML-em (np. '<==>'), dlatego parsujemy go wyrażeniami regularnymi.
Numery słów bierzemy z <source>/<translation> (bez ponownej tokenizacji).
"""
import re
from pathlib import Path

DATASETS = ["headlines", "images", "answers-students"]
PREFIX = {"train": "STSint.input", "test": "STSint.testinput"}
TYPES = ["EQUI", "OPPO", "SPE1", "SPE2", "SIMI", "REL", "NOALI"]

SENT_RE = re.compile(r'<sentence id="(\d+)" status="([^"]*)">(.*?)</sentence>', re.S)
TOK_RE = re.compile(r"^\s*(\d+)\s+(.*?)\s*:\s*$")
# linia w pliku .wa: "1 2 <==> 3 // TYP // OCENA // tekst <==> tekst"
WA_ALI_RE = re.compile(r"^\s*([\d ]+?)\s*<==>\s*([\d ]+?)\s*//\s*([^/]+?)\s*//\s*([^/]+?)\s*//(.*)$")
# linia w completion / odpowiedzi modelu: "1 2 <==> 3 // TYP // OCENA"
OUT_ALI_RE = re.compile(r"^\s*(\d+(?: \d+)*)\s*<==>\s*(\d+(?: \d+)*)\s*//\s*([A-Z0-9_]+)\s*//\s*([1-5]|NIL)\s*$")
CHUNKS_RE = re.compile(r"^\s*CHUNKS ([12]):\s*(.*)$")


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n").rstrip("\r") for l in f]


def parse_wa(path):
    """Zwraca listę par: dict(pair_id, status, comment1, comment2, tokens1, tokens2, alignments)."""
    text = Path(path).read_text(encoding="utf-8")
    pairs = []
    for m in SENT_RE.finditer(text):
        pid, status, body = int(m.group(1)), m.group(2), m.group(3)
        comments = re.findall(r"^\s*//\s?(.*)$", body.split("<source>")[0], re.M)
        def toks(tag):
            block = re.search(rf"<{tag}>(.*?)</{tag}>", body, re.S).group(1)
            out = []
            for line in block.strip("\n").split("\n"):
                if not line.strip():
                    continue
                tm = TOK_RE.match(line)
                assert tm, f"{path} id={pid}: zła linia tokenu {line!r}"
                assert int(tm.group(1)) == len(out) + 1, f"{path} id={pid}: numeracja tokenów"
                out.append(tm.group(2))
            return out
        t1, t2 = toks("source"), toks("translation")
        alis = []
        ablock = re.search(r"<alignment>(.*?)</alignment>", body, re.S).group(1)
        for line in ablock.split("\n"):
            if not line.strip():
                continue
            am = WA_ALI_RE.match(line)
            assert am, f"{path} id={pid}: zła linia dopasowania {line!r}"
            ids1 = [int(x) for x in am.group(1).split()]
            ids2 = [int(x) for x in am.group(2).split()]
            alis.append(dict(ids1=ids1, ids2=ids2, type=am.group(3).strip(),
                             score=am.group(4).strip(), raw=line.strip()))
        pairs.append(dict(pair_id=pid, status=status,
                          comment1=comments[0] if len(comments) > 0 else " ".join(t1),
                          comment2=comments[1] if len(comments) > 1 else " ".join(t2),
                          tokens1=t1, tokens2=t2, alignments=alis))
    return pairs


def parse_chunk_line(line):
    """'[ 12 ] [ killed ] [ in bus accident ]' -> [['12'], ['killed'], ['in','bus','accident']]"""
    chunks = re.findall(r"\[(.*?)\]", line)
    return [c.split() for c in chunks]


def format_ids(ids):
    return " ".join(str(i) for i in ids)


def ali_to_line(a):
    """Linia completion: numery bez tekstu chunków."""
    return f"{format_ids(a['ids1'])} <==> {format_ids(a['ids2'])} // {a['type']} // {a['score']}"
