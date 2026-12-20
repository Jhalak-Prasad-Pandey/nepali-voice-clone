"""Speak Nepali text in a cloned voice with Swar (F5-TTS, IndicF5-based), zero-shot.

Usage:
  .venv/bin/python scripts/swar_say.py --ref REF.wav --ref_text "exact transcript of REF" \
      --text "नमस्ते, ..." --out outputs/hello.wav [--seeds 0 1 2] [--cfg 2.0] [--nfe 32] [--speed 1.0]

  --text can also be a path to a .txt file (one sentence or paragraph per line -> one wav per line).
Several --seeds write one take per seed (out_s0.wav, out_s1.wav, ...) so you can pick the best.
"""
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SWAR = os.environ.get("SWAR_SRC") or next(
    (d for d in (os.path.join(PROJ, "third_party", "swar"), os.path.join(os.path.dirname(PROJ), "_thirdparty", "swar"))
     if os.path.isdir(d)), os.path.join(PROJ, "third_party", "swar"))
sys.path[:0] = [os.path.join(SWAR, "pipeline"), SWAR]

from clone import patch_f5_chunker, set_pace, speed_for, to_model_text  # noqa: E402
from frontend import normalize  # noqa: E402

CKPT = os.path.join(PROJ, "models", "swar", "podvoices_ema.pt")
VOCAB = os.path.join(PROJ, "models", "swar", "vocab.txt")


def load():
    import torch
    from f5_tts.api import F5TTS
    patch_f5_chunker()
    tts = F5TTS(model="F5TTS_Base", ckpt_file=CKPT, vocab_file=VOCAB,
                device="cuda" if torch.cuda.is_available() else "cpu")
    tts.ema_model.float()  # IndicF5-derived weights give NaN/noise in fp16
    return tts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref_text", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--nfe", type=int, default=32)
    ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()

    lines = ([l.strip() for l in open(a.text, encoding="utf-8") if l.strip()]
             if os.path.isfile(a.text) else [a.text])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tts = load()
    rt = normalize(a.ref_text)
    set_pace(rt, a.ref)
    stem, ext = os.path.splitext(a.out)
    for i, line in enumerate(lines):
        gen = to_model_text(line, "chars")
        for seed in a.seeds:
            out = stem + (f"_{i + 1:02d}" if len(lines) > 1 else "") + (f"_s{seed}" if len(a.seeds) > 1 else "") + (ext or ".wav")
            t0 = time.time()
            tts.infer(ref_file=a.ref, ref_text=rt, gen_text=gen, file_wave=out, nfe_step=a.nfe, seed=seed,
                      cfg_strength=a.cfg, speed=speed_for(gen, a.speed), remove_silence=True)
            print(f"wrote {out}  ({time.time() - t0:.1f}s)  text: {line[:60]}", flush=True)
    import torch
    if torch.cuda.is_available():
        print(f"peak GPU memory (PyTorch): {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
