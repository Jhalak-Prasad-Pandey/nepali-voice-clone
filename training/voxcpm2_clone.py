"""Clone a voice in Nepali with VoxCPM2 (OpenBMB, 2B) on a cloud GPU (Colab T4 16 GB: ~5.8 GB used, ~2.3 s per s of audio).

Systems: stock = VoxCPM2 as released (no Nepali in its 30 languages, but it reads Devanagari via Hindi)
         run1  = + ampixa/voxcpm2-nepali LoRA adapters/run1_ivr_step3500 (~47 h of Nepali)
         run2  = + ampixa/voxcpm2-nepali LoRA adapters/run2_d2_step2500 (~152 h of Nepali)
Inputs ($VOX_IN, default /content/voxin): ref.wav, ref.txt (exact transcript of ref.wav), lines.tsv (name<TAB>text)
Output ($VOX_OUT, default /content/vox_out): vox_<system>/<name>_s<seed>.wav (48 kHz) + timings.txt,
        zipped to $VOX_OUT.zip at the end.
Settings follow ampixa's infer.py ("ultimate" cloning = reference audio + its transcript, VAD-trimmed reference,
cfg 3.0, 10 timesteps, bad-case retry).
Env: SYSTEMS=stock,run1,run2  SEEDS=2 (takes per line)  DTYPE=bfloat16|float32 (bf16 worked on a T4)
Each system runs in its own child process (reloading the 2B model in one process got Colab's process killed).
"""
import gc
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
IN = os.environ.get("VOX_IN", "/content/voxin")
OUT = os.environ.get("VOX_OUT", "/content/vox_out")
BASE, BASE_REV = "openbmb/VoxCPM2", "32279effe8c19989596f05d353d1447f51d9e915"
REPO = "ampixa/voxcpm2-nepali"
ADAPTERS = {"run1": "adapters/run1_ivr_step3500", "run2": "adapters/run2_d2_step2500"}
VOXCPM_COMMIT = "cce58a5b59303c9bd63d12f23afe6a49a4a80c59"
DTYPE = os.environ.get("DTYPE", "bfloat16")
SEEDS = int(os.environ.get("SEEDS", "2"))
SYSTEMS = os.environ.get("SYSTEMS", "stock,run1,run2").split(",")


def log(m):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {m}", flush=True)


if not os.environ.get("VOX_CHILD"):
    # driver: one fresh process per system (reloading the 2B model in one process got the run killed), skip finished ones
    n_lines = sum(1 for l in open(f"{IN}/lines.tsv", encoding="utf-8") if "\t" in l)
    for name in SYSTEMS:
        d = f"{OUT}/vox_{name}"
        if os.path.isdir(d) and len([f for f in os.listdir(d) if f.endswith(".wav")]) >= n_lines * SEEDS:
            log(f"skip {name}: already complete")
            continue
        r = subprocess.run([sys.executable, os.path.abspath(__file__)], env={**os.environ, "VOX_CHILD": "1", "SYSTEMS": name})
        log(f"{name} exited with code {r.returncode}")
    shutil.make_archive(OUT, "zip", OUT)
    log(f"ALL DONE, zip {OUT}.zip {os.path.getsize(OUT + '.zip') / 2**20:.1f} MB")
    sys.exit(0)

try:
    import voxcpm  # noqa: F401
except ImportError:
    log("installing VoxCPM")
    subprocess.run(f'pip install -q "git+https://github.com/OpenBMB/VoxCPM@{VOXCPM_COMMIT}" huggingface_hub soundfile',
                   shell=True, check=True)

import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from voxcpm import VoxCPM  # noqa: E402

log(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, dtype {DTYPE}")
base = snapshot_download(BASE, revision=BASE_REV)
if DTYPE != "bfloat16":  # local view of the snapshot with a different dtype in config.json
    local = "/content/voxcpm2_" + DTYPE
    os.makedirs(local, exist_ok=True)
    for f in os.listdir(base):
        if f != "config.json" and not os.path.exists(f"{local}/{f}"):
            os.symlink(os.path.realpath(f"{base}/{f}"), f"{local}/{f}")
    cfg = json.load(open(f"{base}/config.json"))
    cfg["dtype"] = DTYPE
    json.dump(cfg, open(f"{local}/config.json", "w"), indent=1)
    base = local
lora_root = snapshot_download(REPO, allow_patterns=[v + "/*" for v in ADAPTERS.values()])
log("downloads done")

ref = f"{IN}/ref.wav"
ref_text = open(f"{IN}/ref.txt", encoding="utf-8").read().strip()
jobs = [l.rstrip("\n").split("\t", 1) for l in open(f"{IN}/lines.tsv", encoding="utf-8") if "\t" in l]
os.makedirs(OUT, exist_ok=True)
timing = open(f"{OUT}/timings.txt", "a")

for name in SYSTEMS:
    lora = None if name == "stock" else f"{lora_root}/{ADAPTERS[name]}"
    model = VoxCPM(voxcpm_model_path=base, zipenhancer_model_path=None, enable_denoiser=False, optimize=False,
                   device="cuda", lora_weights_path=lora)
    tts = model.tts_model
    cache = tts.build_prompt_cache(trim_silence_vad=True, prompt_text=ref_text, prompt_wav_path=ref,
                                   reference_wav_path=ref)
    od = f"{OUT}/vox_{name}"
    os.makedirs(od, exist_ok=True)
    log(f"{name}: model loaded, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    for jn, text in jobs:
        for seed in range(SEEDS):
            t = time.time()
            wav, _, _ = tts.generate_with_prompt_cache(
                target_text=" ".join(text.split()), prompt_cache=cache, min_len=2, max_len=4096, inference_timesteps=10,
                cfg_value=3.0, retry_badcase=True, retry_badcase_max_times=3, retry_badcase_ratio_threshold=1.0, seed=seed)
            w = wav.squeeze(0).float().cpu().numpy().astype(np.float32)
            sf.write(f"{od}/{jn}_s{seed}.wav", w, tts.sample_rate, subtype="PCM_16")
            dur, took = len(w) / tts.sample_rate, time.time() - t
            timing.write(f"vox_{name}\t{jn}\t{seed}\t{dur:.2f}\t{took:.1f}\n")
            timing.flush()
            log(f"{name} {jn} s{seed}: {dur:.1f}s audio in {took:.1f}s")
    log(f"done: {name}, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    del model, tts, cache
    gc.collect()
    torch.cuda.empty_cache()

