# Nepali voice clone

**Clone your own voice in Nepali, then type text and hear it in your voice.** It runs on a 4 GB laptop GPU, or free in
the browser on Google Colab if you have no GPU. Everything here was built and measured on one real voice:
every number in the docs comes from an actual run.

```bash
bash setup/install_omnivoice.sh                                  # once: ~6 GB, NVIDIA GPU (or CUDA=cpu)
mkdir -p voices/me && cp my_clip.wav voices/me/ref.wav            # 5-12 s of you talking naturally
echo "क्लिपमा बोलेका ठ्याक्कै शब्दहरू" > voices/me/ref.txt          # its exact transcript
.venv-omni/bin/python scripts/speak.py "नमस्कार साथीहरू! आज म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँछु।"
```

**No GPU?** [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jhalak-Prasad-Pandey/nepali-voice-clone/blob/main/notebooks/1_clone_omnivoice_colab.ipynb) Upload a clip, type, and listen,
on Google's free GPU. → [Tutorial 03](docs/tutorial/03-clone-on-colab.md)

## Start here: the tutorial

| | |
|---|---|
| [Overview and choosing a path](docs/tutorial/README.md) | which route fits your hardware; the 5 ideas you need |
| [01 – Record your voice](docs/tutorial/01-record-your-voice.md) | what to record and how; making the reference clip |
| [02 – Clone on your laptop](docs/tutorial/02-clone-on-your-laptop.md) | install, `speak.py`, writing text that comes out well |
| [03 – Clone on Colab (no GPU)](docs/tutorial/03-clone-on-colab.md) | OmniVoice and VoxCPM2 + Nepali LoRA notebooks |
| [04 – Build a dataset](docs/tutorial/04-build-a-dataset.md) | clean, cut, ASR-check, align long drafts to a script |
| [05 – Fine-tune on Colab](docs/tutorial/05-fine-tune-on-colab.md) | LoRA on a free T4 in ~41 min (and why we didn't keep it) |
| [06 – Test and compare](docs/tutorial/06-test-and-compare.md) | blind A/B tests + pronunciation, timbre, prosody numbers |
| [07 – Troubleshooting](docs/tutorial/07-troubleshooting.md) | every problem we hit, with the fix |
| [Case study](docs/case-study.md) | what we tried, in order, with all results |

## What we found

| Approach | Pronunciation error ↓ | Sounds-like-you ↑ | Pace (real: 13.5 letters/s) | Runs on |
|---|---|---|---|---|
| **OmniVoice zero-shot + free-talk reference** | **5.8 %** | **0.84** | 10.3 (slower) | **4 GB GPU**, Colab, CPU |
| VoxCPM2 + Nepali LoRA (run1) | 7.5 % | 0.78 | **13.2** | Colab T4 (~6 GB) |
| VoxCPM2 stock | 7.8 % | 0.79 | 12.8 | Colab T4 |
| OmniVoice + LoRA fine-tuned on 23 min | ~4–5 %* | 0.73–0.83* | 11–13.6* | 4 GB GPU |

\* measured on a different set of 6 test sentences, so not directly comparable with the rows above.

- **Zero-shot OmniVoice with a natural-talk reference won every blind listening test. It is the final choice.**
  The voice owner found the 23-minute fine-tune clearly worse, and all three VoxCPM2 versions "so bad".
- **VoxCPM2 with a Nepali add-on** has the closest speaking *pace* on paper, but lost by ear. It also needs a cloud GPU.
- **The reference clip matters as much as the model.** Natural talk beat read-aloud sentences.
- Speed on an RTX 3050 4 GB: **~1 s of compute per second of speech, 2 GB VRAM.**

Details: [case study](docs/case-study.md).

## Repository layout

```
scripts/
  speak.py                 ★ text -> WAV in a cloned voice (OmniVoice, optional LoRA; GPU/CPU)
  common.py                shared helpers: paths, Nepali normalizer, CER, Kriti ASR, speaker similarity
  swar_say.py              zero-shot with Swar (F5-TTS), for comparison
  data/                    recordings -> dataset: analyze_audio, prep_data, prep_more, align_drafts, build_dataset
  eval/                    blind tests and scores: vox_compare, blind_compare, score_ckpts, prosody_stats, ...
  browser/                 optional: lets an AI assistant drive your own Colab tab (DevTools protocol)
training/
  omnivoice_lora_train.py  LoRA fine-tune + test samples (Colab or Kaggle)
  voxcpm2_clone.py         VoxCPM2 stock / + Nepali LoRA run1 / run2 cloning (Colab)
  kaggle/                  Kaggle kernel + private dataset metadata
notebooks/                 Colab notebooks (generated from the scripts by build_notebooks.py)
setup/                     install_omnivoice.sh (inference), install_tools.sh (data + eval), install_browser_tools.sh
voices/                    your voices: <name>/ref.wav + ref.txt (+ lora/). Git-ignored, except the README
recordings/                RECORDING_SCRIPT.md: what to read (audio is git-ignored)
data/scripts/              *.example.*: format of story scripts ({a|b} = variants) and drafts.tsv for aligning long takes
data/transcripts/          *.example.*: format of corrected free-talk transcripts and the exclusion list
data/dataset/              built by build_dataset.py (git-ignored)
examples/test_lines.tsv    six test lines (intro, casual, question, numbers, tech words, story)
docs/                      tutorial/, case-study.md, research.md
```

Two Python environments, because the tools pin older libraries: `.venv-omni` (OmniVoice, for `speak.py` and
`local_samples.py`) and `.venv` (Kriti ASR, ECAPA, Swar/F5, for `data/` and `eval/`).

## Privacy and ethics

Only clone **your own voice, or a voice whose owner agreed**, and never use a clone to deceive people. A clean voice
clip or a trained adapter is enough for anyone to make that person say anything. So recordings, `voices/*/`,
dataset audio and transcripts, story scripts, adapters and outputs are **git-ignored**. Only `*.example.*` files
showing the formats are in the repo. The author's own recordings, texts and trained adapters are not published.

## Credits and licenses

This repo's code and docs: [MIT](LICENSE). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).


- [OmniVoice](https://github.com/k2-fsa/OmniVoice) (k2-fsa): Apache-2.0
- [VoxCPM2](https://github.com/OpenBMB/VoxCPM) (OpenBMB): Apache-2.0. Nepali LoRA
  [ampixa/voxcpm2-nepali](https://huggingface.co/ampixa/voxcpm2-nepali): Apache-2.0
- [Swar](https://github.com/Naamche-Labs/swar) (Naamche Labs): code MIT, weights CC BY-SA 4.0. We use its Nepali
  text normalizer, and its Kriti Nepali ASR (ONNX export, from the Swar release `Aarjan/swar` on Hugging Face)
- ECAPA speaker model: [speechbrain/spkrec-ecapa-voxceleb](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb), Apache-2.0
