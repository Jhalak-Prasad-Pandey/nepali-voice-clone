# 02 – Clone on your laptop (4 GB NVIDIA GPU is enough)

OmniVoice runs comfortably on a 4 GB laptop GPU: we use **~2.0 GB of VRAM** and get **~0.8–1.0 s of compute per
second of speech** on an RTX 3050 Mobile (4 GB). Without an NVIDIA GPU it also runs on the CPU, at ~18 s per second
of speech. That's fine for a few sentences but slow for a video script. In that case use [Colab](03-clone-on-colab.md).

Tested on Linux (Python 3.11, NVIDIA driver 595, PyTorch 2.8 + CUDA 12.8). On Windows use WSL2 (Ubuntu), or Colab.

## 1. Install

You need `git`, `ffmpeg` and [`uv`](https://docs.astral.sh/uv/) (a fast Python installer):

```bash
sudo apt install git ffmpeg                       # Debian/Ubuntu; use your distro's package manager otherwise
curl -LsSf https://astral.sh/uv/install.sh | sh   # then open a new terminal
```

Get this repository and install the inference environment (`.venv-omni`, ~6 GB including CUDA PyTorch, plus the
0.8 GB OmniVoice model):

```bash
git clone <this repo URL> nepali-voice-clone && cd nepali-voice-clone
bash setup/install_omnivoice.sh                # NVIDIA GPU (needs driver >= 570 for CUDA 12.8)
# CUDA=cpu bash setup/install_omnivoice.sh     # no NVIDIA GPU
# CUDA=cu126 bash setup/install_omnivoice.sh   # older driver (>= 560)
```

What it does: creates `.venv-omni` (Python 3.11), installs PyTorch 2.8, OmniVoice at the tested commit `e3c7218`
with LoRA support, clones [Swar](https://github.com/Naamche-Labs/swar) into `third_party/swar` (its Nepali text
normalizer turns `25000` into `पच्चिस हजार`), and downloads the model. Check your GPU with `nvidia-smi`.

## 2. (optional) The tools environment

Only needed for data preparation ([04](04-build-a-dataset.md)) and the automatic checks ([06](06-test-and-compare.md)):

```bash
bash setup/install_tools.sh        # .venv: Kriti Nepali ASR, ECAPA speaker model, librosa, F5-TTS/Swar
```

It's a separate environment because Swar/F5-TTS need `numpy<2` and an older PyTorch than OmniVoice.

## 3. Make your voice

From [01](01-record-your-voice.md): a 5-12 s clip of you and its exact transcript.

```bash
mkdir -p voices/myname
ffmpeg -i piece.m4a -ac 1 -ar 24000 voices/myname/ref.wav
echo "क्लिपमा बोलेका ठ्याक्कै शब्दहरू" > voices/myname/ref.txt
```

## 4. Speak

```bash
.venv-omni/bin/python scripts/speak.py "नमस्कार साथीहरू! आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँछु।"
#   -> outputs/speak/<date_time>.wav
```

`--voice myname` picks the voice. It can be left out when `voices/` contains only one voice. More examples:

```bash
# a whole script from a text file: split into sentences, joined with natural pauses
.venv-omni/bin/python scripts/speak.py script.txt --out script.wav

# three different takes of the same line: keep the best (takes differ in rhythm and small slips)
.venv-omni/bin/python scripts/speak.py "तपाईंलाई के लाग्छ, पैसा ठूलो कि खुसी?" --takes 3

# many lines, one model load (TSV: name<TAB>text). An example with 6 test lines:
.venv-omni/bin/python scripts/speak.py --batch examples/test_lines.tsv --outdir outputs/test

# a clip that isn't in voices/
.venv-omni/bin/python scripts/speak.py "..." --ref clip.wav --ref-text "क्लिपका शब्दहरू"

# faster / slower, on CPU, with a fine-tuned adapter
.venv-omni/bin/python scripts/speak.py "..." --speed 1.1
.venv-omni/bin/python scripts/speak.py "..." --device cpu
.venv-omni/bin/python scripts/speak.py "..." --lora colab/results/out/adapters/checkpoint-2000
```

Each run prints its speed and the peak GPU memory, e.g.:

```
model + voice loaded in 7s on cuda  (ref voices/me/ref.wav)
outputs/test/06_story.wav  audio 26.2s  made in 20.8s  (0.79s per second of speech)
peak GPU memory: 1964 MiB
```

## How it fits in 4 GB

`speak.py` loads OmniVoice in fp16 on the GPU, and on GPUs under 8 GB it moves the **audio codec** (the part that
turns audio into tokens and back) to the CPU. The language model stays on the GPU. That keeps peak VRAM at ~2 GB.
It also sets `USE_HUB_KERNELS=NO`, so no unverified GPU code is downloaded from the Hugging Face Hub.

## Writing text that comes out well

- **Numbers:** digits, dates (`2081/05/12`), times and `रू 500` are turned into words automatically (Swar normalizer).
  `--no-normalize` turns that off.
- Some words come out slurred. In our tests `पच्चिस` sounded like `पच`. If a word keeps failing, respell it the way
  it's said, or rephrase it.
- **Punctuation shapes the rhythm.** End sentences with `।` `?` `!`, and use commas where you'd take a breath.
  Long text is split at sentence ends (and at commas past 160 characters).
- English words work in Latin script (`YouTube`) or Devanagari (`युट्युब`). Try both.
- Make 2–3 `--takes` of important lines and pick by ear. Takes really do differ.

Next: [06 – Test and compare](06-test-and-compare.md) to check different references fairly, or
[03](03-clone-on-colab.md) to try VoxCPM2.
