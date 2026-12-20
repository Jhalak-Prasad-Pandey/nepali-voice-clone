"""Assemble the final fine-tuning dataset from all cleaned sources.

Sources (each one is optional; use what you have):
  data/clean/part_a/NN.wav          read sentences; text = line NN of recordings/RECORDING_SCRIPT.md
  data/transcripts/free_talk.tsv    hand-corrected transcripts of data/clean/free_talk/ft_NNN.wav
  data/clean/more_clips.tsv         aligned clips from long draft recordings (scripts/data/align_drafts.py)
  data/transcripts/exclude.txt      ids to leave out (misread sentence, restart inside a clip, personal details, ...)
Output (data/dataset/):
  wavs/*.wav (24 kHz mono 16-bit), train.jsonl / dev.jsonl (OmniVoice format: id, audio_path, text, language_id),
  metadata.csv (F5-TTS format: audio_file|text), and with --zip also data/dataset.zip (the file you upload to Colab).

Usage: .venv/bin/python scripts/data/build_dataset.py [--zip] [--dev 10]
"""
import argparse
import csv
import json
import os
import random
import shutil
import sys
import zipfile

import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import CLEAN, DATASET as OUT, PROJ, SR, script_lines  # noqa: E402

LANG = "npi"          # OmniVoice language id for Nepali
TRANSCRIPTS = os.path.join(PROJ, "data", "transcripts")


def read_tsv(path):
    if not os.path.isfile(path):
        return []
    lines = [l for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def excluded():
    path = os.path.join(TRANSCRIPTS, "exclude.txt")
    if not os.path.isfile(path):
        return set()
    return {l.split("#")[0].strip() for l in open(path, encoding="utf-8")} - {""}


def collect():
    """[(id, source wav, text, kind), ...] in a fixed order (so the dev split is reproducible)."""
    items = []
    for n, text in sorted(script_lines().items()):
        src = os.path.join(CLEAN, "part_a", f"{n:02d}.wav")
        if os.path.isfile(src):
            items.append((f"read_{n:02d}", src, text, "read"))
    for r in read_tsv(os.path.join(TRANSCRIPTS, "free_talk.tsv")):
        items.append((f"talk_{r['id'][3:]}", os.path.join(CLEAN, "free_talk", f"{r['id']}.wav"), r["text"].strip(), "talk"))
    for r in read_tsv(os.path.join(CLEAN, "more_clips.tsv")):
        name = os.path.splitext(os.path.basename(r["file"]))[0]
        items.append((f"story_{name}", os.path.join(PROJ, r["file"]), r["text"], r["story"]))
    skip = excluded()
    return [it for it in items if it[0] not in skip]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", action="store_true", help="also write data/dataset.zip for uploading to Colab")
    ap.add_argument("--dev", type=int, default=10, help="held-out clips for the eval loss (default 10)")
    a = ap.parse_args()

    items = collect()
    if not items:
        sys.exit("No clips found. Run scripts/data/prep_data.py first (and see docs/tutorial/04-build-a-dataset.md).")
    shutil.rmtree(os.path.join(OUT, "wavs"), ignore_errors=True)
    os.makedirs(os.path.join(OUT, "wavs"))
    rows = []
    for uid, src, text, kind in items:
        w, sr = sf.read(src, dtype="float32")
        assert sr == SR and w.ndim == 1, (src, sr, w.shape)
        sf.write(os.path.join(OUT, "wavs", f"{uid}.wav"), w, sr, subtype="PCM_16")
        rows.append({"id": uid, "audio_path": f"wavs/{uid}.wav", "text": text, "language_id": LANG,
                     "kind": kind, "dur": round(len(w) / sr, 2)})

    # dev clips come from the long story clips when there are enough of them (they're the most typical speech)
    rng = random.Random(0)
    story = [r for r in rows if r["kind"].startswith("story")]
    pool = story if len(story) >= 4 * a.dev else rows
    dev_ids = {r["id"] for r in rng.sample(pool, min(a.dev, max(1, len(pool) // 10)))}
    for split, sel in (("train", lambda r: r["id"] not in dev_ids), ("dev", lambda r: r["id"] in dev_ids)):
        with open(os.path.join(OUT, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in filter(sel, rows):
                f.write(json.dumps({k: r[k] for k in ("id", "audio_path", "text", "language_id")}, ensure_ascii=False) + "\n")
    with open(os.path.join(OUT, "metadata.csv"), "w", encoding="utf-8") as f:
        f.write("audio_file|text\n")
        for r in rows:
            f.write(f"{r['audio_path']}|{r['text']}\n")

    tot = sum(r["dur"] for r in rows)
    by = {}
    for r in rows:
        by.setdefault(r["kind"], [0, 0.0])
        by[r["kind"]][0] += 1
        by[r["kind"]][1] += r["dur"]
    print(f"dataset: {len(rows)} clips, {tot / 60:.1f} min  (train {len(rows) - len(dev_ids)}, dev {len(dev_ids)})")
    for k, (n, d) in sorted(by.items()):
        print(f"  {k:22} {n:4d} clips {d / 60:5.1f} min")
    ds = sorted(r["dur"] for r in rows)
    print(f"  clip length: min {ds[0]:.1f}s  median {ds[len(ds) // 2]:.1f}s  max {ds[-1]:.1f}s")
    if tot < 10 * 60:
        print("  note: under 10 minutes. Fine-tuning on this little speech rarely beats zero-shot cloning.")

    if a.zip:
        zpath = os.path.join(PROJ, "data", "dataset.zip")
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for f in ("train.jsonl", "dev.jsonl", "metadata.csv"):
                z.write(os.path.join(OUT, f), f)
            for f in sorted(os.listdir(os.path.join(OUT, "wavs"))):
                z.write(os.path.join(OUT, "wavs", f), f"wavs/{f}")
        print(f"wrote {zpath} ({os.path.getsize(zpath) / 2**20:.0f} MB) -> upload this in notebooks/3_finetune_omnivoice_lora.ipynb")


if __name__ == "__main__":
    main()
