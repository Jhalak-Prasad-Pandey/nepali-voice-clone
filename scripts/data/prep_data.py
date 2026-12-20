"""Prepare the user's recordings for cloning and fine-tuning.

Input (any format ffmpeg can read: m4a, wav, mp3, ogg, ...):
  recordings/part_a/NN.*   one file per sentence; NN = the sentence number in recordings/RECORDING_SCRIPT.md
  recordings/free_talk.*   1-3 minutes of natural, unscripted talk (optional but recommended)

- part_a/NN.*  -> data/clean/part_a/NN.wav (24 kHz mono, trimmed, loudness-matched) + script text
- free_talk.*  -> data/clean/free_talk/ft_NNN.wav cut at pauses into ~3-12 s pieces + ASR transcript draft
- every clip is read back with Kriti (Nepali ASR) -> CER vs. its text, to catch wrong/misread sentences
Writes data/clean/metadata.csv (file|text|source|asr|cer), data/clean/free_talk_asr.tsv (ASR drafts: copy to
data/transcripts/free_talk.tsv and correct them by ear) and prints a report.

Usage: .venv/bin/python scripts/data/prep_data.py
"""
import csv
import glob
import os
import re
import subprocess
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import PROJ, SR, cer, kriti, script_lines  # noqa: E402,F401  (cer is re-used by other scripts)

REC = os.path.join(PROJ, "recordings")
OUT = os.path.join(PROJ, "data", "clean")
TARGET_RMS_DB, PEAK_DB = -20.0, -1.0
PAD = 0.15


def load(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).copy()


def level(w):
    """Voiced-frame RMS to TARGET_RMS_DB, then make sure the peak stays under PEAK_DB."""
    rms = librosa.feature.rms(y=w, frame_length=1024, hop_length=256)[0]
    thr = np.percentile(rms, 95) * 0.1
    voiced = rms[rms > thr]
    cur = 20 * np.log10(np.sqrt(np.mean(voiced ** 2)) + 1e-9)
    w = w * 10 ** ((TARGET_RMS_DB - cur) / 20)
    peak = np.abs(w).max()
    lim = 10 ** (PEAK_DB / 20)
    if peak > lim:
        w = w * lim / peak
    return w.astype(np.float32)


def trim(w, top_db=40):
    _, (a, b) = librosa.effects.trim(w, top_db=top_db, frame_length=1024, hop_length=256)
    a, b = max(0, a - int(PAD * SR)), min(len(w), b + int(PAD * SR))
    return w[a:b]


def split_pauses(w, top_db=35, bridge=0.35, min_sec=3.0, max_sec=12.0):
    """Speech islands (gaps < bridge s merged), packed into pieces of at most max_sec, cut only at pauses."""
    isl = []
    for a, b in librosa.effects.split(w, top_db=top_db, frame_length=2048, hop_length=256):
        if isl and (a - isl[-1][1]) / SR < bridge:
            isl[-1][1] = b
        else:
            isl.append([int(a), int(b)])
    pieces, cur = [], None
    for a, b in isl:
        if cur and (b - cur[0]) / SR <= max_sec:
            cur[1] = b
        else:
            if cur:
                pieces.append(cur)
            cur = [a, b]
    if cur:
        pieces.append(cur)
    out = []
    for a, b in pieces:
        if (b - a) / SR < min_sec and out and (b - out[-1][0]) / SR <= max_sec + 3:
            out[-1][1] = b          # too short: glue onto the previous piece if it still fits
        else:
            out.append([a, b])
    return [(max(0, a - int(PAD * SR)), min(len(w), b + int(PAD * SR))) for a, b in out if (b - a) / SR >= 1.5]



def main():
    os.makedirs(f"{OUT}/part_a", exist_ok=True)
    os.makedirs(f"{OUT}/free_talk", exist_ok=True)
    rows = []
    lines = script_lines()
    for p in sorted(glob.glob(f"{REC}/part_a/*")):
        m = re.match(r"(\d+)", os.path.basename(p))
        if not m or int(m.group(1)) not in lines:
            continue
        n = int(m.group(1))
        w = level(trim(load(p)))
        dst = f"{OUT}/part_a/{n:02d}.wav"
        sf.write(dst, w, SR, subtype="PCM_16")
        rows.append({"file": os.path.relpath(dst, PROJ), "text": lines[n], "source": "script"})
    for p in sorted(glob.glob(f"{REC}/free_talk.*")):
        w = load(p)
        for i, (a, b) in enumerate(split_pauses(w)):
            dst = f"{OUT}/free_talk/ft_{i:03d}.wav"
            sf.write(dst, level(w[a:b]), SR, subtype="PCM_16")
            rows.append({"file": os.path.relpath(dst, PROJ), "text": "", "source": "free_talk"})

    k = kriti()
    for r, (hyp, conf) in zip(rows, k.read_conf([os.path.join(PROJ, r["file"]) for r in rows])):
        r["asr"], r["conf"] = hyp, float(conf)
        if r["source"] == "free_talk":
            r["text"] = hyp            # ASR draft -> needs human review
        r["cer"] = cer(r["text"], hyp) if r["source"] == "script" else float("nan")
        r["dur"] = sf.info(os.path.join(PROJ, r["file"])).duration

    with open(f"{OUT}/metadata.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "text", "source", "dur", "asr", "conf", "cer"], delimiter="|")
        wr.writeheader()
        for r in rows:
            wr.writerow({**r, "dur": f"{r['dur']:.2f}", "conf": f"{r['conf']:.3f}", "cer": f"{r['cer']:.3f}"})
    with open(f"{OUT}/free_talk_asr.tsv", "w", encoding="utf-8") as f:
        f.write("# ASR drafts of your free talk. Copy to data/transcripts/free_talk.tsv, fix every word by ear,\n"
                "# and delete lines you don't want in the dataset (personal details, mumbling).\nid\ttext\n")
        for r in rows:
            if r["source"] == "free_talk":
                f.write(f"{os.path.splitext(os.path.basename(r['file']))[0]}\t{r['text']}\n")

    print(f"{'file':28} {'dur':>5} {'CER':>5} {'conf':>5}  heard")
    for r in rows:
        flag = " <-- CHECK" if r["source"] == "script" and r["cer"] > 0.15 else ""
        c = f"{100 * r['cer']:4.0f}%" if r["source"] == "script" else "  -  "
        print(f"{r['file']:28} {r['dur']:5.1f} {c} {r['conf']:5.2f}  {r['asr'][:70]}{flag}")
    a = [r for r in rows if r["source"] == "script"]
    ft = [r for r in rows if r["source"] == "free_talk"]
    print(f"\nscript clips {len(a)} ({sum(r['dur'] for r in a):.0f}s, median CER {100 * np.median([r['cer'] for r in a]):.1f}%), "
          f"free-talk pieces {len(ft)} ({sum(r['dur'] for r in ft):.0f}s)")


if __name__ == "__main__":
    main()
