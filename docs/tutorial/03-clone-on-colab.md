# 03 – Clone on Google Colab (no GPU needed)

Google Colab gives you a free **NVIDIA T4 (16 GB)** in the browser. All you need is a Google account. This repo has
ready notebooks in [`notebooks/`](../../notebooks):

| Notebook | Model | Use it for |
|---|---|---|
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jhalak-Prasad-Pandey/nepali-voice-clone/blob/main/notebooks/1_clone_omnivoice_colab.ipynb) `1_clone_omnivoice_colab.ipynb` | OmniVoice (same as `speak.py`) | **Start here.** Clearest Nepali in our tests |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jhalak-Prasad-Pandey/nepali-voice-clone/blob/main/notebooks/2_clone_voxcpm2_colab.ipynb) `2_clone_voxcpm2_colab.ipynb` | VoxCPM2 2B + Nepali LoRA | Experiment: lost our blind test clearly, but voices differ, so try it. Too big for a 4 GB laptop |
| [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Jhalak-Prasad-Pandey/nepali-voice-clone/blob/main/notebooks/3_finetune_omnivoice_lora_colab.ipynb) `3_finetune_omnivoice_lora_colab.ipynb` | OmniVoice + training | [05 – Fine-tune](05-fine-tune-on-colab.md) |

Each notebook is **self-contained**: the needed script is embedded, so it works without cloning this repo.

## Open a notebook in Colab

1. Click an **Open in Colab** button above. Or download the `.ipynb` file and use **File → Upload notebook** at
   <https://colab.research.google.com>.
2. Optional: **File → Save a copy in Drive**, so your changes are kept.
3. **Runtime → Change runtime type → T4 GPU → Save.** Without this step everything runs on CPU, or fails.

## Notebook 1: OmniVoice (about 15 minutes the first time)

| Cell | What happens |
|---|---|
| 1. Install | installs OmniVoice (commit `e3c7218`) and Swar's Nepali normalizer. ~2 min |
| speak.py | writes the same `speak.py` as in this repo |
| 2. Upload reference | file picker: choose a **5-12 s** clip of your voice. It's converted to 24 kHz mono and played back |
| 3. Transcript | type **exactly** what you say in that clip |
| 4. Text | type what you want to hear; choose the number of takes and the speed. The players appear below the cell |
| 5. Script file | optional: upload a `.txt` with a whole script |
| 6. Download | everything you made, as one zip |

On a T4 the model loads in under a minute, and generation is faster than real time.

## Notebook 2: VoxCPM2 + Nepali add-on (about 20 minutes the first time)

VoxCPM2 (OpenBMB, 2B parameters) speaks 30 languages, but not Nepali. The community adapters from
[ampixa/voxcpm2-nepali](https://huggingface.co/ampixa/voxcpm2-nepali) teach it Nepali:

| `SYSTEMS` | Meaning | Our result (6 new lines, 2 takes each, best take) |
|---|---|---|
| `run1` (default) | + LoRA trained on ~47 h of Nepali | pronunciation errors 7.5 %, pace **13.2 chars/s** (the speaker's own: 13.5), pitch range 7.2 st (own: 8.2) |
| `stock` | VoxCPM2 as released | 7.8 %, flatter melody (5.5 st) |
| `run2` | + LoRA trained on ~152 h | 9.2 %. More data did not help here |
| `stock,run1,run2` | all three, for comparing | |

(For comparison, OmniVoice in notebook 1: 5.8 %, pace 10.3 chars/s, range 12.7 st.)

**By ear, in a blind test, the speaker rejected all three VoxCPM2 versions** and kept OmniVoice. The closer pace on
paper didn't help. Your voice may behave differently, so compare blind yourself ([06](06-test-and-compare.md)).

Steps: upload the reference, type its transcript, type your lines in `LINES` (**one line = one audio file**; write
numbers as words: this notebook has no normalizer), choose `SYSTEMS` and `TAKES`, then run. The first run downloads
~5 GB. After that, speed is ~2.3 s of compute per second of speech; GPU use is ~5.8 GB.

How it clones: VoxCPM2's "ultimate cloning" mode uses the reference audio **and** its transcript, a VAD-trimmed
reference, CFG 3.0, 10 diffusion steps, and automatic retry of bad takes. These are the settings from ampixa's own
inference script.

## Colab tips

- **Free GPU time is limited** (a few hours a day, varies). Close the session when done:
  **Runtime → Disconnect and delete runtime**. Files in `/content` disappear then, so download first.
- An **"Are you still there?"** box may appear during long runs. Tick it, or the session stops.
- **Big downloads can stall** in the browser. Keep files under ~100 MB, or zip them in parts (notebook 3 does this).
- Uploaded voice clips stay in your Colab session only. Delete the runtime when finished.
