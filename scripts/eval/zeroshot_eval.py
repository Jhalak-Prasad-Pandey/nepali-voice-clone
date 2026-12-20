"""Zero-shot baseline: build reference prompts from the user's clips, generate test sentences with Swar,
score every take (Kriti read-back CER + ECAPA similarity to the user's real voice), write a report.

Usage: .venv/bin/python scripts/eval/zeroshot_eval.py [--seeds 0 1] [--nfe 32]
Output: outputs/zeroshot/<ref>_<sentence>_s<seed>.wav, outputs/zeroshot/report.tsv, outputs/zeroshot/best_*.wav
"""
import argparse
import csv
import os
import sys
import time

import librosa
import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE)]
from common import CLEAN, PROJ, SpeakerSim, best_take, cer, kriti, normalize  # noqa: E402
from swar_say import load  # noqa: E402
from clone import set_pace, speed_for, to_model_text  # noqa: E402  (Swar's pipeline/clone.py)

SR = 24000
OUT = os.path.join(PROJ, "outputs", "zeroshot")

# references = consecutive clean script clips joined with short pauses (exact transcripts known)
REFS = {
    "refA": ["01", "02", "19"],
    "refB": ["15", "28", "04"],
    "refC": ["10", "06", "05"],
}
TESTS = [
    "नमस्ते साथीहरू, आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँदैछु।",
    "नेपालमा धेरै सुन्दर ठाउँहरू छन्, जस्तै पोखरा, लुम्बिनी र सगरमाथा।",
    "यदि तपाईंलाई यो भिडियो मन पर्‍यो भने लाइक र सब्सक्राइब गर्न नबिर्सनुहोस्।",
    "मैले हिजो बजारबाट तीन किलो आलु र दुई किलो प्याज किनेँ।",
    "प्रविधिले हाम्रो जीवनलाई सजिलो बनाएको छ, तर यसको सही प्रयोग गर्नु जरुरी छ।",
]


def script_texts():
    rows = list(csv.DictReader(open(os.path.join(CLEAN, "metadata.csv"), encoding="utf-8"), delimiter="|"))
    return {os.path.splitext(os.path.basename(r["file"]))[0]: r["text"] for r in rows if r["source"] == "script"}


def build_refs():
    texts = script_texts()
    os.makedirs(OUT, exist_ok=True)
    refs = {}
    gap = np.zeros(int(0.35 * SR), np.float32)
    for name, ids in REFS.items():
        parts = []
        for i in ids:
            parts += [sf.read(os.path.join(CLEAN, "part_a", f"{i}.wav"), dtype="float32")[0], gap]
        w = np.concatenate(parts[:-1])
        path = os.path.join(OUT, f"{name}.wav")
        sf.write(path, w, SR, subtype="PCM_16")
        refs[name] = (path, " ".join(texts[i] for i in ids))
    return refs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--cfg", type=float, default=2.0)
    a = ap.parse_args()

    refs = build_refs()
    tts = load()
    spk = SpeakerSim().fit()
    self_sim = spk.self_sim

    rows = []
    for rname, (rpath, rtext) in refs.items():
        rt = normalize(rtext)
        set_pace(rt, rpath)
        for si, text in enumerate(TESTS, 1):
            gen = to_model_text(text, "chars")
            for seed in a.seeds:
                out = os.path.join(OUT, f"{rname}_t{si}_s{seed}.wav")
                t0 = time.time()
                tts.infer(ref_file=rpath, ref_text=rt, gen_text=gen, file_wave=out, nfe_step=a.nfe, seed=seed,
                          cfg_strength=a.cfg, speed=speed_for(gen, 1.0), remove_silence=True)
                rows.append({"file": os.path.basename(out), "ref": rname, "test": si, "seed": seed, "text": text,
                             "gen_sec": round(time.time() - t0, 1), "dur": round(sf.info(out).duration, 2)})
                print(f"{rows[-1]['file']}  {rows[-1]['gen_sec']}s", flush=True)

    heard = kriti().read([os.path.join(OUT, r["file"]) for r in rows])
    for r, h in zip(rows, heard):
        r["heard"] = h
        r["cer"] = round(cer(r["text"], h), 3)
        r["sim"] = round(spk.sim(os.path.join(OUT, r["file"])), 3)

    with open(os.path.join(OUT, "report.tsv"), "w", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)

    print(f"\nreal-voice self-similarity (ceiling): {self_sim:.3f}")
    print(f"{'ref':5} {'CER%':>6} {'sim':>6}")
    for rname in refs:
        rr = [r for r in rows if r["ref"] == rname]
        print(f"{rname:5} {100 * np.mean([r['cer'] for r in rr]):6.1f} {np.mean([r['sim'] for r in rr]):6.3f}")
    # best take per test sentence: lowest CER (within 3 points), then highest similarity
    for si in range(1, len(TESTS) + 1):
        rr = [r for r in rows if r["test"] == si]
        best = best_take(rr)
        dst = os.path.join(OUT, f"best_t{si}.wav")
        sf.write(dst, sf.read(os.path.join(OUT, best["file"]))[0], SR)
        print(f"best_t{si}.wav <- {best['file']}  CER {100 * best['cer']:.0f}%  sim {best['sim']:.3f}  heard: {best['heard'][:60]}")
    print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
