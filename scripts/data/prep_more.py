"""Segment the long draft recordings in recordings/more into 3-12 s clips at pauses, level them, and transcribe each
clip with Kriti (Nepali ASR). Which files to use (and which script each one reads) is listed in data/scripts/drafts.tsv.
Output: data/clean/more/<slug>/NNN.wav and data/clean/more_kriti.tsv

Usage: .venv/bin/python scripts/data/prep_more.py
"""
import csv
import os
import sys

import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_data import PROJ, SR, kriti, level, load, split_pauses  # noqa: E402

SRC = os.path.join(PROJ, "recordings", "more")
OUT = os.path.join(PROJ, "data", "clean", "more")
DRAFTS_TSV = os.path.join(PROJ, "data", "scripts", "drafts.tsv")


def drafts():
    """[(file name in recordings/more, slug, script name), ...] from data/scripts/drafts.tsv"""
    if not os.path.isfile(DRAFTS_TSV):
        sys.exit(f"{DRAFTS_TSV} not found: copy data/scripts/drafts.example.tsv to it and list your recordings")
    rows = [l.rstrip("\n").split("\t") for l in open(DRAFTS_TSV, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return [tuple(r[:3]) for r in rows[1:]]


def main():
    rows = []
    for name, slug, _ in drafts():
        w = load(os.path.join(SRC, name))
        os.makedirs(os.path.join(OUT, slug), exist_ok=True)
        for i, (a, b) in enumerate(split_pauses(w)):
            dst = os.path.join(OUT, slug, f"{i:03d}.wav")
            sf.write(dst, level(w[a:b]), SR, subtype="PCM_16")
            rows.append({"file": os.path.relpath(dst, PROJ), "slug": slug, "idx": i, "start": round(a / SR, 2),
                         "dur": round((b - a) / SR, 2)})
        print(f"{slug}: {sum(r['slug'] == slug for r in rows)} clips", flush=True)
    k = kriti()
    for r, (t, c) in zip(rows, k.read_conf([os.path.join(PROJ, r["file"]) for r in rows])):
        r["kriti"], r["kconf"] = t, round(float(c), 3)
    with open(os.path.join(PROJ, "data", "clean", "more_kriti.tsv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    print(f"total clips {len(rows)}, {sum(r['dur'] for r in rows) / 60:.1f} min")


if __name__ == "__main__":
    main()
