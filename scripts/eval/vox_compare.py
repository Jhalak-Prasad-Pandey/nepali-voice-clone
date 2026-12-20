"""Blind comparison: OmniVoice winner vs VoxCPM2 (stock / Nepali LoRA run1 / run2), same reference + same 6 lines.

Expects outputs/vox_compare/<system>/<name>_s<seed>.wav (or <name>_t<take>.wav from speak.py --takes). For every system and line, keeps the take with the lowest
Kriti CER (within 3 points), then the higher voice similarity. Writes outputs/vox_compare/option_N.wav (your real
voice first, then the 6 lines), per-line files in outputs/vox_compare/by_line/, and _key.txt (don't peek).
Usage: .venv/bin/python scripts/eval/vox_compare.py [lines.tsv]
"""
import collections
import glob
import os
import random
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import PROJ, SpeakerSim, best_take, cer, kriti  # noqa: E402

D = os.path.join(PROJ, "outputs", "vox_compare")
SR = 24000
LINES_TSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(PROJ, "examples", "test_lines.tsv")
LINES = [l.rstrip("\n").split("\t", 1) for l in open(LINES_TSV, encoding="utf-8") if "\t" in l and not l.startswith("#")]
REF = os.environ.get("REAL_INTRO", os.path.join(PROJ, "data", "clean", "free_talk", "ft_003.wav"))  # your real voice, played first


def main():
    systems = sorted(d for d in os.listdir(D) if os.path.isdir(os.path.join(D, d)) and d not in ("by_line",))
    files = sorted(glob.glob(os.path.join(D, "*", "*_s[0-9].wav")) + glob.glob(os.path.join(D, "*", "*_t[0-9].wav")))
    files = [f for f in files if os.path.basename(os.path.dirname(f)) in systems]
    spk = SpeakerSim().fit()

    text_of = dict(LINES)
    heard = kriti().read(files)
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for f, h in zip(files, heard):
        system = os.path.basename(os.path.dirname(f))
        name = os.path.basename(f)[:-4].rsplit("_", 1)[0]
        by[system][name].append({"file": f, "cer": cer(text_of[name], h), "sim": spk.sim(f), "heard": h,
                                 "dur": librosa.get_duration(path=f)})

    rng = random.Random(11)
    order = systems[:]
    rng.shuffle(order)
    gap = np.zeros(int(0.9 * SR), np.float32)
    intro = librosa.load(REF, sr=SR)[0]
    os.makedirs(os.path.join(D, "by_line"), exist_ok=True)
    rows = []
    for k, system in enumerate(order, 1):
        parts = [intro / np.abs(intro).max() * 0.6, gap, gap]
        bests = []
        for name, _ in LINES:
            b = best_take(by[system][name])
            bests.append(b)
            w = librosa.load(b["file"], sr=SR)[0]
            w = w / max(1e-6, np.abs(w).max()) * 0.6          # same loudness for a fair comparison
            parts += [w, gap]
            sf.write(os.path.join(D, "by_line", f"{name}__option_{k}.wav"), w, SR, subtype="PCM_16")
        sf.write(os.path.join(D, f"option_{k}.wav"), np.concatenate(parts), SR, subtype="PCM_16")
        rows.append((k, system, 100 * np.mean([b["cer"] for b in bests]), np.mean([b["sim"] for b in bests]),
                     [round(100 * b["cer"]) for b in bests]))
        print(f"option_{k}: CER {rows[-1][2]:.1f}%  sim {rows[-1][3]:.3f}  per line {rows[-1][4]}")

    with open(os.path.join(D, "_key.txt"), "w") as f:
        for k, system, ce, si, per in rows:
            f.write(f"option_{k}: {system}\tCER {ce:.1f}%\tsim {si:.3f}\tper-line CER {per}\n")
    with open(os.path.join(D, "_heard.tsv"), "w", encoding="utf-8") as f:
        for system in systems:
            for name, _ in LINES:
                for t in by[system][name]:
                    f.write(f"{system}\t{os.path.basename(t['file'])}\t{100 * t['cer']:.1f}\t{t['sim']:.3f}\t{t['heard']}\n")


if __name__ == "__main__":
    main()
