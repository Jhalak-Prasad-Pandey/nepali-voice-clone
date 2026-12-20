"""Speaking-style numbers: pitch level, pitch range and speaking rate of generated speech vs your real recordings.

Timbre similarity (ECAPA) can't hear "it sounds like me but not the way I talk". These three numbers can:
  pitch Hz   median F0 (your voice height)
  range st   10-90 percentile pitch spread in semitones (flat/robotic = small, over-acted = large)
  chars/s    Devanagari letters per second of speech (your pace)

Usage:
  .venv/bin/python scripts/eval/prosody_stats.py colab/results/out           # fine-tune samples (report.tsv)
  .venv/bin/python scripts/eval/prosody_stats.py --wavs outputs/vox_compare examples/test_lines.tsv
      # every sub-folder of --wavs is one system; files are <name>_s<seed>.wav, <name>_t<take>.wav or <name>.wav, text from the TSV
"""
import argparse
import csv
import glob
import json
import os
import re
import sys

import librosa
import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def stats(path, text):
    """(median pitch Hz, pitch range in semitones, letters per second of speech)"""
    y, sr = librosa.load(path, sr=16000)
    f0, vf, _ = librosa.pyin(y, fmin=70, fmax=400, sr=sr, frame_length=1024)
    f0 = f0[vf & ~np.isnan(f0)]
    st = 12 * np.log2(f0 / np.median(f0))
    speech = sum(e - s for s, e in librosa.effects.split(y, top_db=35)) / sr
    chars = len([c for c in text if c.isalpha() or "ऀ" <= c <= "ॿ"])
    return np.median(f0), np.percentile(st, 90) - np.percentile(st, 10), chars / max(speech, 0.1)


def real_voice():
    rows = [json.loads(l) for f in ("train", "dev") for l in open(f"{PROJ}/data/dataset/{f}.jsonl", encoding="utf-8")]
    return np.array([stats(f"{PROJ}/data/dataset/{r['audio_path']}", r["text"]) for r in rows[::4]])


def show(name, s):
    print(f"{name:22}{np.median(s[:, 0]):9.0f}{np.median(s[:, 1]):9.1f}{np.median(s[:, 2]):8.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", help="folder with report.tsv (from score_ckpts.py)")
    ap.add_argument("--wavs", help="folder of system sub-folders")
    ap.add_argument("lines", nargs="?", help="name<TAB>text TSV for --wavs")
    a = ap.parse_args()

    print(f"{'':22}{'pitch Hz':>9}{'range st':>9}{'chars/s':>8}")
    show("YOUR REAL VOICE", real_voice())
    if a.wavs:
        lines_tsv = a.lines or a.results
        text = dict(l.rstrip("\n").split("\t", 1) for l in open(lines_tsv, encoding="utf-8") if "\t" in l and not l.startswith("#"))
        for d in sorted(glob.glob(os.path.join(a.wavs, "*", ""))):
            s = []
            for f in sorted(glob.glob(os.path.join(d, "*.wav"))):
                name = re.sub(r"_[st]\d+$", "", os.path.basename(f)[:-4])
                if name in text:
                    s.append(stats(f, text[name]))
            if s:
                show(os.path.basename(d.rstrip("/")), np.array(s))
        return
    if not a.results:
        sys.exit(__doc__)
    rows = list(csv.DictReader(open(os.path.join(a.results, "report.tsv"), encoding="utf-8"), delimiter="\t"))
    for m in sorted({r["model"] for r in rows}, key=lambda m: -1 if m == "base" else int(m.split("-")[1])):
        for ref in sorted({r["ref"] for r in rows}):
            rr = [r for r in rows if r["model"] == m and r["ref"] == ref]
            if rr:
                show(f"{m} {ref}", np.array([stats(os.path.join(a.results, r["file"]), r["text"]) for r in rr]))


if __name__ == "__main__":
    main()
