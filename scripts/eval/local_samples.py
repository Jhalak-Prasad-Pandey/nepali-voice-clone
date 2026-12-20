"""Render the same test samples as the cloud fine-tune run (2 refs x 6 sentences), locally on a 4 GB GPU, for chosen
adapters. Handy when you only downloaded the adapters, or want to try a checkpoint the cloud run didn't render.

Usage: .venv-omni/bin/python scripts/eval/local_samples.py colab/results/out checkpoint-750 [checkpoint-250 ...]
Writes <out>/samples/<checkpoint>/{talk,read}_<n>.wav (same layout as the cloud samples, so score_ckpts.py works).
"""
import json
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
from omnivoice import OmniVoice  # noqa: E402
from omnivoice.utils.lora import load_lora_adapter  # noqa: E402

PROJ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(PROJ, "training"))
from omnivoice_lora_train import TESTS, pick_refs  # noqa: E402  (same sentences + references as the cloud run)

DATA = os.path.join(PROJ, "data", "dataset")


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    out = os.path.abspath(sys.argv[1])
    rows = {}
    for f in ("train", "dev"):
        for line in open(os.path.join(DATA, f"{f}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            r["audio_path"] = os.path.join(DATA, r["audio_path"])
            rows[r["id"]] = r
    refs = pick_refs(rows, out)
    for name in sys.argv[2:]:
        model = OmniVoice.from_pretrained("k2-fsa/OmniVoice", device_map="cuda:0", dtype=torch.float16)
        if name != "base":
            model = load_lora_adapter(model, os.path.join(out, "adapters", name))
        model.audio_tokenizer.to("cpu")  # 4 GB GPU
        od = os.path.join(out, "samples", name)
        os.makedirs(od, exist_ok=True)
        for rname, (rpath, rtext) in refs.items():
            prompt = model.create_voice_clone_prompt(ref_audio=rpath, ref_text=rtext)
            for n, text in enumerate(TESTS, 1):
                torch.manual_seed(0)
                audio = model.generate(text=text, language="npi", voice_clone_prompt=prompt)
                sf.write(os.path.join(od, f"{rname}_{n}.wav"), audio[0], 24000)
                print(f"{name} {rname}_{n}", flush=True)
        del model
        torch.cuda.empty_cache()
    print(f"peak GPU memory: {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
