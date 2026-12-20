"""LoRA fine-tune OmniVoice (k2-fsa) on one speaker's Nepali dataset, then render test sentences from the base model
and the checkpoints so they can be compared by ear. Runs on Colab (1x T4) or Kaggle (2x T4); about 41 min on a T4.

Input : a folder with train.jsonl, dev.jsonl, wavs/  (made by scripts/data/build_dataset.py --zip)
Output ($WORK/out):
  samples/<model>/<ref>_<n>.wav   base + checkpoint-500/1000/1500/2000, refs: talk (free talk), read (read sentences)
  adapters/checkpoint-XXX/        adapter_config.json + adapter_model.safetensors (~100 MB each)
  train.log, eval_losses.txt

Environment (all optional):
  WORK=/content/work  INPUT_GLOB=/content/dataset/**/train.jsonl  GPUS=0     (Colab; defaults are for Kaggle)
  STEPS=2000  SAVE_EVERY=250  LORA_R=16  LR=1e-4  BATCH_TOKENS=2048
"""
import glob
import json
import os
import shutil
import subprocess
import sys
import time

T0 = time.time()
OMNI_COMMIT = "e3c7218"
WORK = os.environ.get("WORK", "/kaggle/working")              # Colab: /content/work
INPUT_GLOB = os.environ.get("INPUT_GLOB", "/kaggle/input/**/train.jsonl")
GPUS = os.environ.get("GPUS", "0,1")                            # Colab (1x T4): "0"
NGPU = len(GPUS.split(","))
OUT = f"{WORK}/out"
STEPS = int(os.environ.get("STEPS", "2000"))
SAVE_EVERY = int(os.environ.get("SAVE_EVERY", "250"))
LORA_R = int(os.environ.get("LORA_R", "16"))
LR = float(os.environ.get("LR", "1e-4"))
BATCH_TOKENS = int(os.environ.get("BATCH_TOKENS", "2048"))       # 4096 ran out of memory on a T4 at step ~318
LANG = "npi"
TESTS = [
    "नमस्ते साथीहरू, आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँदैछु।",
    "नेपालमा धेरै सुन्दर ठाउँहरू छन्, जस्तै पोखरा, लुम्बिनी र सगरमाथा।",
    "यदि तपाईंलाई यो भिडियो मन पर्‍यो भने लाइक र सब्सक्राइब गर्न नबिर्सनुहोस्।",
    "मैले हिजो बजारबाट तीन किलो आलु र दुई किलो प्याज किनेँ।",
    "प्रविधिले हाम्रो जीवनलाई सजिलो बनाएको छ, तर यसको सही प्रयोग गर्नु जरुरी छ।",
    "आज म तपाईंहरूलाई एउटा रमाइलो कथा सुनाउँछु, ध्यान दिएर सुन्नुहोला।",
]


def log(msg):
    print(f"[{(time.time() - T0) / 60:6.1f} min] {msg}", flush=True)


def sh(cmd, env=None):
    log(f"$ {cmd}")
    subprocess.run(cmd, shell=True, check=True, env={**os.environ, **(env or {})})


def pick_refs(rows, workdir):
    """Reference clips for the test samples: {"talk": (wav, text), "read": (wav, text)}.
    Uses talk_003 and read_01+02+19 when they exist (the original project), else picks automatically:
    the free-talk clip closest to 8 s, and three read sentences joined with short pauses."""
    import numpy as np
    import soundfile as sf

    def dur(r):
        return sf.info(r["audio_path"]).duration

    refs = {}
    talk = rows.get("talk_003")
    if talk is None:
        cands = [r for k, r in rows.items() if k.startswith("talk_")] or \
                [r for k, r in rows.items() if not k.startswith("read_")] or list(rows.values())
        talk = min(cands, key=lambda r: abs(dur(r) - 8.0))
    refs["talk"] = (talk["audio_path"], talk["text"])
    read_ids = [i for i in ("read_01", "read_02", "read_19") if i in rows]
    if len(read_ids) < 3:
        read_ids = sorted(k for k in rows if k.startswith("read_"))[:3]
    if read_ids:
        parts, texts = [], []
        for i in read_ids:
            w, sr = sf.read(rows[i]["audio_path"], dtype="float32")
            parts += [w, np.zeros(int(0.35 * sr), np.float32)]
            texts.append(rows[i]["text"])
        sf.write(f"{workdir}/ref_read.wav", np.concatenate(parts[:-1]), sr)
        refs["read"] = (f"{workdir}/ref_read.wav", " ".join(texts))
    return refs


def main():
    os.makedirs(OUT, exist_ok=True)
    os.environ["USE_HUB_KERNELS"] = "NO"          # don't fetch unverified kernels from the Hub
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"   # less fragmentation (T4 OOM at bs 4096)
    sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

    # ---------- install (same OmniVoice commit we'll use locally) ----------
    sh(f'pip install -q "omnivoice[lora] @ git+https://github.com/k2-fsa/OmniVoice.git@{OMNI_COMMIT}"')
    sh("pip list 2>/dev/null | grep -iE '^(torch|torchaudio|transformers|accelerate|peft|omnivoice) '")

    # ---------- data ----------
    src = os.path.dirname(glob.glob(INPUT_GLOB, recursive=True)[0])
    log(f"dataset at {src}")
    data = f"{WORK}/data"
    os.makedirs(data, exist_ok=True)
    for split in ("train", "dev"):
        with open(f"{src}/{split}.jsonl", encoding="utf-8") as fi, open(f"{data}/{split}.jsonl", "w", encoding="utf-8") as fo:
            n = 0
            for line in fi:
                r = json.loads(line)
                r["audio_path"] = os.path.join(src, r["audio_path"])
                assert os.path.exists(r["audio_path"]), r["audio_path"]
                fo.write(json.dumps(r, ensure_ascii=False) + "\n")
                n += 1
        log(f"{split}: {n} clips")

    # ---------- stage 0: audio -> tokens ----------
    tok = f"{WORK}/tokens"
    for split in ("train", "dev"):
        sh(f"python -m omnivoice.scripts.extract_audio_tokens --input_jsonl {data}/{split}.jsonl "
           f"--tar_output_pattern {tok}/{split}/audios/shard-%06d.tar "
           f"--jsonl_output_pattern {tok}/{split}/txts/shard-%06d.jsonl "
           f"--tokenizer_path bosonai/higgs-audio-v2-tokenizer --nj_per_gpu 1 --loader_workers 2 "
           f"--min_num_shards 4 --shuffle True", env={"CUDA_VISIBLE_DEVICES": GPUS})

    # ---------- stage 1: LoRA fine-tune ----------
    cfg = {
        "llm_name_or_path": "Qwen/Qwen3-0.6B",
        "audio_vocab_size": 1025, "audio_mask_id": 1024, "num_audio_codebook": 8,
        "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2],
        "drop_cond_ratio": 0.1, "prompt_ratio_range": [0.0, 0.3], "mask_ratio_range": [0.0, 1.0],
        "language_ratio": 0.8, "use_pinyin_ratio": 0.0, "instruct_ratio": 0.0, "only_instruct_ratio": 0.0,
        "resume_from_checkpoint": None, "init_from_checkpoint": "k2-fsa/OmniVoice",
        "use_lora": True, "lora_r": LORA_R, "lora_alpha": 2 * LORA_R, "lora_dropout": 0.05, "lora_bias": "none",
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        "lora_modules_to_save": ["audio_embeddings", "audio_heads"],
        "learning_rate": LR, "weight_decay": 0.01, "max_grad_norm": 1.0,
        "steps": STEPS, "seed": 42, "warmup_type": "ratio", "warmup_ratio": 0.05, "warmup_steps": 0,
        "attn_implementation": "sdpa", "max_sample_tokens": 2000, "min_sample_tokens": 50, "max_batch_size": 16,
        "batch_tokens": BATCH_TOKENS, "gradient_accumulation_steps": 1, "num_workers": 2,
        "mixed_precision": "fp16", "allow_tf32": False,          # T4: no bf16 / tf32
        "logging_steps": 20, "eval_steps": SAVE_EVERY, "save_steps": SAVE_EVERY, "keep_last_n_checkpoints": -1,
    }
    json.dump(cfg, open(f"{WORK}/train_config.json", "w"), indent=1)
    json.dump({"train": [{"manifest_path": [f"{tok}/train/data.lst"]}],
               "dev": [{"manifest_path": [f"{tok}/dev/data.lst"]}]}, open(f"{WORK}/data_config.json", "w"))
    exp = f"{WORK}/exp"
    try:
        sh(f"accelerate launch --gpu_ids {GPUS} --num_processes {NGPU} --num_machines 1 --mixed_precision fp16 "
           f"--dynamo_backend no -m omnivoice.cli.train --train_config {WORK}/train_config.json "
           f"--data_config {WORK}/data_config.json --output_dir {exp}")
    finally:
        if os.path.exists(f"{exp}/train.log"):
            shutil.copy(f"{exp}/train.log", f"{OUT}/train.log")
            with open(f"{exp}/train.log") as f, open(f"{OUT}/eval_losses.txt", "w") as g:
                g.writelines(l for l in f if "Eval Loss" in l or "Saved checkpoint" in l)

    ckpts = sorted(glob.glob(f"{exp}/checkpoint-*"), key=lambda p: int(p.rsplit("-", 1)[1]))
    log(f"checkpoints: {[os.path.basename(c) for c in ckpts]}")
    for c in ckpts:
        d = f"{OUT}/adapters/{os.path.basename(c)}"
        os.makedirs(d, exist_ok=True)
        for f in os.listdir(c):
            if f.startswith("adapter_") or f.endswith(".json") and "config" in f:
                shutil.copy(os.path.join(c, f), d)

    # ---------- samples: base + every checkpoint ----------
    import soundfile as sf
    import torch
    from omnivoice import OmniVoice
    from omnivoice.utils.lora import load_lora_adapter

    rows = {json.loads(l)["id"]: json.loads(l) for f in ("train", "dev") for l in open(f"{data}/{f}.jsonl", encoding="utf-8")}
    refs = pick_refs(rows, WORK)

    pick = [c for c in ckpts if int(c.rsplit("-", 1)[1]) % max(SAVE_EVERY, STEPS // 4) == 0 or c == ckpts[-1]]
    for name, ck in [("base", None)] + [(os.path.basename(c), c) for c in pick]:
        model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
        if ck:
            model = load_lora_adapter(model, ck)
        od = f"{OUT}/samples/{name}"
        os.makedirs(od, exist_ok=True)
        for rname, (rpath, rtext) in refs.items():
            prompt = model.create_voice_clone_prompt(ref_audio=rpath, ref_text=rtext)
            for n, text in enumerate(TESTS, 1):
                torch.manual_seed(0)
                audio = model.generate(text=text, language=LANG, voice_clone_prompt=prompt)
                sf.write(f"{od}/{rname}_{n}.wav", audio[0], 24000)
        log(f"samples done: {name}")
        del model
        torch.cuda.empty_cache()

    shutil.rmtree(exp, ignore_errors=True)       # optimizer states etc. are big; adapters were copied
    shutil.rmtree(tok, ignore_errors=True)
    sh(f"du -sh {OUT}; find {OUT} -maxdepth 2 | head -50")
    log("ALL DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        raise
