# scripts/diagnose_liked.py
"""Hitung sebaran label 'liked' (jawaban seeker) pada film saran yang kita pakai (K1)."""
import json
from collections import Counter
from pathlib import Path

RAW_DIR = Path("data/raw/redial")
REPORT = Path("docs/liked_report.txt")
lines = []


def log(*a):
    text = " ".join(str(x) for x in a)
    print(text)
    lines.append(text)


def load(name):
    with (RAW_DIR / name).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def qdict(row, key):
    q = row.get(key)
    return q if isinstance(q, dict) else {}


def suggested(row, key):
    return {m for m, lab in qdict(row, key).items()
            if isinstance(lab, dict) and lab.get("suggested") == 1}


for name in ("train_data.jsonl", "test_data.jsonl"):
    rows = load(name)
    liked = Counter()
    contoh = None
    for r in rows:
        agreed = suggested(r, "initiatorQuestions") & suggested(r, "respondentQuestions")
        init = qdict(r, "initiatorQuestions")
        for mid in agreed:
            lab = init.get(mid)
            if isinstance(lab, dict):
                liked[lab.get("liked", "tidak ada field liked")] += 1
                contoh = contoh or lab
            else:
                liked["tidak ada label"] += 1
    total = sum(liked.values())
    log(f"\n=== {name} ===")
    log("Total film saran (K1):", total)
    for v, n in sorted(liked.items(), key=lambda x: str(x[0])):
        log(f"  liked = {v!r}: {n} ({100 * n / total:.1f}%)" if total else f"  {v!r}: {n}")
    log("Contoh satu label mentah:", contoh)

REPORT.write_text("\n".join(lines), encoding="utf-8")
print("\nLaporan di", REPORT)