"""Score every system in outputs/compare (Kriti CER + ECAPA similarity to the user's real voice), keep the best take
per sentence per system, and write blind listening files option_1..N.wav (real voice first, then 5 clone sentences).
The option -> system key goes to outputs/compare/_key.txt (don't peek before listening).

Usage: .venv/bin/python scripts/eval/blind_compare.py
"""
import collections
import glob
import os
import random
import re
import sys

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import PROJ, SpeakerSim, best_take, cer, kriti  # noqa: E402

SR = 24000
CMP = os.path.join(PROJ, "outputs", "compare")
REAL_INTRO = os.path.join(PROJ, "data", "clean", "free_talk", "ft_002.wav")


def main():
    tests = [l.strip() for l in open(os.path.join(CMP, "tests.txt"), encoding="utf-8") if l.strip()]
    files = sorted(f for f in glob.glob(os.path.join(CMP, "*_s[0-9].wav")))
    spk = SpeakerSim().fit()

    heard = kriti().read(files)
    by_sys = collections.defaultdict(lambda: collections.defaultdict(list))
    for f, h in zip(files, heard):
        m = re.match(r"(.+)_(\d\d)_s(\d)\.wav$", os.path.basename(f))
        system, ti = m.group(1), int(m.group(2))
        by_sys[system][ti].append({"file": f, "cer": cer(tests[ti - 1], h), "sim": spk.sim(f), "heard": h})

    systems = sorted(by_sys)
    rng = random.Random(7)
    order = systems[:]
    rng.shuffle(order)
    gap = np.zeros(int(0.9 * SR), np.float32)
    intro = sf.read(REAL_INTRO, dtype="float32")[0]
    rows = []
    for k, system in enumerate(order, 1):
        parts = [intro, gap, gap]
        bests = []
        for ti in sorted(by_sys[system]):
            b = best_take(by_sys[system][ti])
            bests.append(b)
            w, sr = sf.read(b["file"], dtype="float32")
            if sr != SR:
                w = librosa.resample(w, orig_sr=sr, target_sr=SR)
            parts += [w / max(1e-6, np.abs(w).max()) * 0.6, gap]   # same loudness for a fair comparison
        sf.write(os.path.join(CMP, f"option_{k}.wav"), np.concatenate(parts), SR, subtype="PCM_16")
        rows.append((k, system, 100 * np.mean([b["cer"] for b in bests]), np.mean([b["sim"] for b in bests])))

    with open(os.path.join(CMP, "_key.txt"), "w") as f:
        for k, system, ce, si in rows:
            f.write(f"option_{k}: {system}\tCER {ce:.1f}%\tsim {si:.3f}\n")
    print("option  CER%   voice-match")
    for k, _, ce, si in rows:
        print(f"  {k}     {ce:4.1f}   {si:.3f}")


if __name__ == "__main__":
    main()
