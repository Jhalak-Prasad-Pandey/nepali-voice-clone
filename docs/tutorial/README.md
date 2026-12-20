# Tutorial: clone your own voice in Nepali

A step-by-step guide that works on a cheap laptop GPU (4 GB), or with **no GPU at all** using free Google Colab.
Every step here was actually done in this project; the numbers quoted are real measurements, not promises
(see [the case study](../case-study.md)).

## Pick your path

| What you have | Do this | Time |
|---|---|---|
| **No GPU / any laptop / phone + browser** | [03 – Clone on Colab](03-clone-on-colab.md) with notebook `1_clone_omnivoice_colab.ipynb` | 15 min |
| **NVIDIA GPU with ≥ 4 GB** (Linux, or Windows with WSL2) | [02 – Clone on your laptop](02-clone-on-your-laptop.md) | 30 min setup, then ~1 s per second of speech |
| Laptop without NVIDIA GPU, want it offline | [02](02-clone-on-your-laptop.md) with `CUDA=cpu` (works, ~18 s per second of speech) | |
| Curious about the bigger VoxCPM2 model + Nepali add-on (lost our test) | [03 – Clone on Colab](03-clone-on-colab.md), notebook `2_clone_voxcpm2_colab.ipynb` | 20 min |
| Zero-shot isn't close enough and you have **lots** of clean speech | [04 – Build a dataset](04-build-a-dataset.md) → [05 – Fine-tune on Colab](05-fine-tune-on-colab.md) | a day |

Everyone starts with **[01 – Record your voice](01-record-your-voice.md)**. Then
[06 – Test and compare](06-test-and-compare.md) shows how to judge results fairly, and
[07 – Troubleshooting](07-troubleshooting.md) collects every problem we hit.

## The steps

1. [Record your voice](01-record-your-voice.md): what to record, how, and why it matters most
2. [Clone on your laptop](02-clone-on-your-laptop.md): install, make a voice, `speak.py`
3. [Clone on Colab (no GPU)](03-clone-on-colab.md): OmniVoice and VoxCPM2 notebooks
4. [Build a dataset](04-build-a-dataset.md): clean, cut, transcribe and check your recordings
5. [Fine-tune on Colab](05-fine-tune-on-colab.md): LoRA training on a free T4, and why we didn't keep it
6. [Test and compare](06-test-and-compare.md): blind listening tests plus three objective numbers
7. [Troubleshooting](07-troubleshooting.md)

## Five ideas you need (plain words)

**Zero-shot cloning.** The model has learned from thousands of voices. You give it one short clip of you plus its
exact transcript (the *reference*), then any new text; it continues "in the same voice". No training. This is what
won in our project.

**The reference is everything.** The model copies everything in the clip: your voice, speed, mood, microphone, room
echo. A calm 8-10 s piece of natural talk gave a better clone than read-aloud sentences. A wrong transcript is the
most common cause of mumbling or skipped words.

**Fine-tuning (LoRA).** Training a small add-on (an *adapter*, ~100 MB) on many minutes of your recordings so the
model knows your voice better. It needs a 16 GB GPU (free on Colab) and lots of clean data. With our 23 minutes it
made the voice *worse* to the speaker's ear, so it's optional.

**Checking pronunciation automatically.** A Nepali speech recognizer (Kriti ASR) listens to the generated audio and
writes down what it hears. Comparing that with the text gives a **CER** (character error rate). Lower is better.
Even real human speech scores 4-10 %, so treat a few % as noise.

**Checking "does it sound like me".** A speaker-recognition model (ECAPA) turns any clip into a voice fingerprint.
Similarity to your real recordings goes from 0 to 1; your own clips score ~0.83 against each other. It measures
*timbre*, not your way of speaking, so we also measure **pitch level, pitch range and speaking pace**. Your ears
decide in the end, which is why every comparison here ends in a **blind listening test**.

## Which model?

Only a few open models can clone a voice in **Nepali**. What we found (full research in [research.md](../research.md)):

| Model | Size | Runs on | Verdict in our project |
|---|---|---|---|
| **OmniVoice** (k2-fsa, Apache-2.0) | 0.6 B | 4 GB GPU, Colab, CPU (slow) | **Winner**: clearest Nepali, closest timbre. Speaks a bit slower than the person |
| VoxCPM2 + `ampixa/voxcpm2-nepali` LoRA run1 | 2 B | ≥ 6 GB GPU (Colab T4) | Closest pace on paper, but clearly lost the blind listening test |
| Swar (Naamche Labs, F5-TTS) | 0.3 B | 4 GB GPU | Good timbre, but "Hindi-like accent" to the speaker's ear |
| Chatterbox multilingual | 0.5 B | | No Nepali (only community fine-tunes) |

## Rules

- **Clone only your own voice, or a voice whose owner said yes.** Don't use it to deceive anyone.
- Keep the recordings, the voice folder and any trained adapter **private**. They're enough for anyone to make
  "you" say anything. This repo's `.gitignore` already keeps them out of git.
