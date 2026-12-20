"""Type Nepali text, get a WAV in a cloned voice. OmniVoice (k2-fsa) zero-shot cloning, optional LoRA adapter.
Runs on a 4 GB NVIDIA laptop GPU (~2 GB used), on any bigger GPU, on Colab, or (slowly) on CPU.

  .venv-omni/bin/python scripts/speak.py "नमस्ते साथीहरू! आज म एउटा नयाँ कुरा सिकाउँछु।"
  .venv-omni/bin/python scripts/speak.py story.txt --out story.wav           # long text: split into sentences
  .venv-omni/bin/python scripts/speak.py --batch lines.tsv --outdir out/     # many lines (name<TAB>text), one model load
  .venv-omni/bin/python scripts/speak.py "..." --takes 3                     # 3 different takes, keep the best one

Which voice:
  --voice NAME         voices/NAME/ref.wav + voices/NAME/ref.txt (+ optional voices/NAME/lora/). If there is only one
                       folder in voices/, it is used by default.
  --ref X.wav --ref-text "exact words spoken in X.wav"      (or --ref-text-file X.txt)
  --lora DIR|none      a LoRA adapter folder (adapter_config.json + adapter_model.safetensors) from the fine-tune

Other options: --seed N  --speed 1.1 (faster)  --device auto|cuda|cpu  --no-normalize  --max-chars 160
Numbers, dates and currency are spoken as Nepali words through Swar's text normalizer when it is installed
(setup/install_omnivoice.sh puts it in ../_thirdparty/swar; or set SWAR_SRC). Otherwise write numbers as words.
"""
import argparse
import glob
import os
import re
import sys
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # don't pull unverified GPU kernels from the Hugging Face Hub
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VOICES = os.path.join(PROJ, "voices")
SR = 24000
MODEL = "k2-fsa/OmniVoice"


# ---------------------------------------------------------------- text
def load_normalizer():
    """Swar's Nepali normalizer (MIT): 25000 -> पच्चिस हजार, 2081/05/12 -> date words, रू 500 -> पाँच सय रुपैयाँ."""
    for d in (os.environ.get("SWAR_SRC"), os.path.join(os.path.dirname(PROJ), "_thirdparty", "swar"),
              os.path.join(PROJ, "third_party", "swar"), "/content/swar"):
        if d and os.path.isdir(os.path.join(d, "frontend")):
            sys.path.insert(0, d)
            from frontend.normalize import normalize
            return lambda t: normalize(t, english=False)   # keep Latin words as they are; OmniVoice reads them
    return None


def chunks(text, max_chars=160):
    """Split long text at sentence ends (। ? ! .), then at commas / spaces if a sentence is still too long."""
    text = re.sub(r"\s+", " ", text).strip()
    out = []
    for s in (s.strip() for s in re.split(r"(?<=[।?!॥.])\s+", text)):
        while len(s) > max_chars:
            cut = s.rfind(",", 0, max_chars)
            cut = cut if cut > 40 else s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            out.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if s:
            out.append(s)
    return out


# ---------------------------------------------------------------- voice
def list_voices():
    return sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(os.path.join(VOICES, "*", "ref.wav")))


def resolve_voice(a):
    """-> (ref wav, ref text, lora dir or None)"""
    if a.ref:
        text = a.ref_text if a.ref_text is not None else (
            open(a.ref_text_file, encoding="utf-8").read().strip() if a.ref_text_file else None)
        if not text:
            sys.exit("--ref needs --ref-text (the exact words spoken in the reference clip) or --ref-text-file")
        lora = None
    else:
        names = list_voices()
        name = a.voice or os.environ.get("VOICE") or (names[0] if len(names) == 1 else None)
        if not name:
            sys.exit(f"Choose a voice with --voice NAME (found: {', '.join(names) or 'none'}) or give --ref/--ref-text.\n"
                     f"A voice is a folder voices/NAME/ with ref.wav and ref.txt; see voices/README.md.")
        d = os.path.join(VOICES, name)
        if not os.path.isfile(os.path.join(d, "ref.wav")) or not os.path.isfile(os.path.join(d, "ref.txt")):
            sys.exit(f"{d} needs ref.wav and ref.txt (see voices/README.md)")
        a.ref, text = os.path.join(d, "ref.wav"), open(os.path.join(d, "ref.txt"), encoding="utf-8").read().strip()
        lora = os.path.join(d, "lora") if os.path.isfile(os.path.join(d, "lora", "adapter_config.json")) else None
    if a.lora:
        lora = None if a.lora == "none" else a.lora
    return a.ref, text, lora


# ---------------------------------------------------------------- model
def load_model(device, lora):
    import torch
    from omnivoice import OmniVoice
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = OmniVoice.from_pretrained(MODEL, device_map=f"{device}:0" if device == "cuda" else "cpu", dtype=dtype)
    if lora:
        from omnivoice.utils.lora import load_lora_adapter
        model = load_lora_adapter(model, lora)
    if device == "cuda" and torch.cuda.get_device_properties(0).total_memory < 8 * 2**30:
        model.audio_tokenizer.to("cpu")   # small GPU: language model on the GPU, audio codec on the CPU (~2 GB VRAM)
    return model, device


def speak(model, prompt, text, seed=0, speed=None, max_chars=160, normalize=None, lang="npi"):
    import numpy as np
    import torch
    if normalize:
        text = normalize(text)
    pieces = []
    for i, c in enumerate(chunks(text, max_chars)):
        torch.manual_seed(seed + i)
        a = model.generate(text=c, language=lang, voice_clone_prompt=prompt, speed=speed)[0]
        a = np.asarray(a, dtype=np.float32).reshape(-1)
        pause = 0.45 if c.endswith(("।", "?", "!", ".", "॥")) else 0.2
        pieces += [a, np.zeros(int(pause * SR), np.float32)]
    w = np.concatenate(pieces[:-1])
    return w / max(1e-6, float(np.abs(w).max())) * 0.9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="?", help="Nepali text, or a .txt file")
    ap.add_argument("--batch", help="TSV file: name<TAB>text per line")
    ap.add_argument("--out", help="output .wav (single text only)")
    ap.add_argument("--outdir", default=os.path.join(PROJ, "outputs", "speak"))
    ap.add_argument("--voice")
    ap.add_argument("--ref")
    ap.add_argument("--ref-text")
    ap.add_argument("--ref-text-file")
    ap.add_argument("--lora", help="adapter folder, or 'none'")
    ap.add_argument("--takes", type=int, default=1, help="how many different takes per text")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--speed", type=float, default=None)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--max-chars", type=int, default=160)
    ap.add_argument("--lang", default="npi", help="OmniVoice language id (npi = Nepali)")
    ap.add_argument("--list-voices", action="store_true")
    a = ap.parse_args()

    if a.list_voices:
        print("\n".join(list_voices()) or "no voices in voices/ (see voices/README.md)")
        return
    if a.batch:
        jobs = [l.rstrip("\n").split("\t", 1) for l in open(a.batch, encoding="utf-8")
                if "\t" in l and not l.startswith("#")]
    elif a.text:
        text = open(a.text, encoding="utf-8").read() if os.path.isfile(a.text) else a.text
        jobs = [(time.strftime("%Y%m%d_%H%M%S"), text)]
    else:
        ap.error("give some text, a .txt file, or --batch file.tsv")
    ref, ref_text, lora = resolve_voice(a)
    normalize = None if a.no_normalize else load_normalizer()
    if normalize is None and any(ch.isdigit() for _, t in jobs for ch in t):
        print("note: the text has digits but Swar's normalizer isn't installed; write numbers as words for best results")

    import soundfile as sf
    import torch
    t0 = time.time()
    model, device = load_model(a.device, lora)
    prompt = model.create_voice_clone_prompt(ref_audio=ref, ref_text=ref_text)
    print(f"model + voice loaded in {time.time() - t0:.0f}s on {device}  (ref {os.path.relpath(ref)}"
          f"{', lora ' + lora if lora else ''})", flush=True)

    if a.out and len(jobs) == 1 and a.takes == 1:
        outs = [[a.out]]
    else:
        os.makedirs(a.outdir, exist_ok=True)
        outs = [[os.path.join(a.outdir, f"{name}{f'_t{k + 1}' if a.takes > 1 else ''}.wav") for k in range(a.takes)]
                for name, _ in jobs]
    for (name, text), paths in zip(jobs, outs):
        for k, out in enumerate(paths):
            t1 = time.time()
            w = speak(model, prompt, text, a.seed + 1000 * k, a.speed, a.max_chars, normalize, a.lang)
            os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
            sf.write(out, w, SR)
            dur, took = len(w) / SR, time.time() - t1
            print(f"{out}  audio {dur:.1f}s  made in {took:.1f}s  ({took / dur:.2f}s per second of speech)", flush=True)
    if device == "cuda":
        print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB", flush=True)


if __name__ == "__main__":
    main()
