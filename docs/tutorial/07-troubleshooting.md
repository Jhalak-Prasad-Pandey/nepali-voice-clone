# 07 – Troubleshooting

Every problem below actually happened in this project.

## Sound quality

| Symptom | Likely cause | Fix |
|---|---|---|
| Sounds like you but "Hindi-like", wrong accent | model trained mostly on Hindi-ish data (Swar/IndicF5, VoxCPM2 stock) | OmniVoice with `language="npi"`; try a different reference |
| Robotic, flat melody | read-aloud reference; VoxCPM2 stock | use a **natural free-talk** reference |
| Skips or garbles words, mumbles at the end | **reference transcript doesn't match the clip** | fix `ref.txt` word for word; cut the clip at a pause |
| A number comes out as a short wrong word (`पच्चिस` → `पच`) | the model's weak spot for that word | `--takes 3` and pick; respell or rephrase |
| A sound like "उ" or a breath at sentence starts | breaths/fillers learned from drafts (seen with the fine-tune) | use zero-shot, or a cleaner reference |
| Background hiss or room echo in the clone | it's in the reference (the model copies the room) | record in a softer room; a cleaner clip |
| Too slow | OmniVoice tends to be ~25 % slower than natural speech | `--speed 1.15` |
| Every take differs | normal (sampling) | `--takes 3`, keep the best; `--seed` makes a take repeatable |

## Installing and running

| Problem | Fix |
|---|---|
| `CUDA out of memory` on a 4 GB GPU | `speak.py` already moves the audio codec to the CPU on GPUs < 8 GB; close other GPU apps (browsers use VRAM too) |
| `torch.cuda.is_available()` is False | NVIDIA driver too old for CUDA 12.8 wheels: `CUDA=cu126 bash setup/install_omnivoice.sh`, or update the driver |
| `numpy` errors in the tools env | Swar/F5-TTS need `numpy<2`; keep the two environments separate (`.venv` and `.venv-omni`) |
| `Swar source not found` | `git clone --depth 1 https://github.com/Naamche-Labs/swar third_party/swar` (or set `SWAR_SRC`) |
| `Kriti ASR model not found` | `.venv/bin/hf download Aarjan/swar --include "kriti_onnx/*" --local-dir models/swar` |
| A warning about Hub kernels | the scripts set `USE_HUB_KERNELS=NO` on purpose; don't enable unverified kernels |
| Swar output is noise/NaN | F5 weights derived from IndicF5 must run in fp32 (`swar_say.py` does this) |
| Swar reference longer than ~12 s | F5 clips the reference and it no longer matches its transcript; keep it under 12 s |

## Colab

| Problem | Fix |
|---|---|
| Everything is slow / "no GPU" | Runtime → Change runtime type → **T4 GPU** |
| OOM during training at step ~300 | batch 4096 tokens is too big for a T4: use 2048 (the default) |
| bf16 errors | the T4 has no bf16: fp16 for OmniVoice training. (VoxCPM2 bf16 inference did work) |
| Process killed when loading a second big model | RAM: run each model in a fresh process (`voxcpm2_clone.py` does this) |
| Big `files.download` never arrives | download in ~100 MB zips (notebook 3, cell 7) |
| Session stopped while you were away | the "Are you still there?" box. Stay near the tab during long runs |
| Your files are gone | `/content` is wiped when the runtime is deleted. Download before closing |

## Fine-tuning

- **Eval loss went 4.0 → 4.7 → 3.5.** Ten dev clips is noise. Listen to checkpoints instead.
- **The fine-tune scored fine but sounded worse.** That's what happened to us. 23 minutes, mostly read-aloud stories,
  taught a "reading" style, and timbre similarity dropped. More natural speech, or simply staying with zero-shot.

## Automating Colab with an AI assistant (optional)

`scripts/browser/` lets a local agent drive **your own, already-open** Colab tab in Brave/Chrome over the DevTools
protocol (start the browser with `--remote-debugging-port`, or allow remote debugging when asked).
`cdp_server.py` holds one connection, because Brave asks for permission on every new one. It listens on 127.0.0.1
only, with a random token in a 0600 file. Under automation, set `Browser.setDownloadBehavior` to a fixed folder for
downloads. **CAPTCHAs are always ticked by the human.** When finished, stop the server and restart the browser
normally so the debugging port is closed.
