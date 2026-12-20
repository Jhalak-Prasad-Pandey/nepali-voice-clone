# 01 – Record your voice

The recording matters more than the model. A clean, natural clip with an exact transcript gives a good clone on any
model; a noisy or misread one gives a bad clone on all of them.

## What to record

| Part | What | Needed for | Time |
|---|---|---|---|
| **B: free talk** | 1–3 minutes of you talking naturally, about anything | **zero-shot cloning (the main path)** | 3 min |
| A: read sentences | the 30 sentences in [`recordings/RECORDING_SCRIPT.md`](../../recordings/RECORDING_SCRIPT.md), one file each | checking quality, a small dataset | 5 min |
| C: lots of speech | 30–60+ minutes: read stories/articles, or clean audio from your videos | fine-tuning only | hours |

For zero-shot cloning you only need **one good 5-12 second piece** of Part B. Record all of A and B anyway: it takes
ten minutes, gives you several references to choose from, and lets the tools measure your real voice.

## How to record

- **Quiet room.** No fan, AC, TV, traffic. A bedroom with curtains, clothes and a bed absorbs echo; an empty tiled
  room doesn't.
- **Phone or mic 15–20 cm from your mouth**, slightly to the side (no breath pops).
- **Talk the way you want the clone to talk.** Calm, natural, your normal pace. The model copies the mood: on Swar's
  tests a calm prompt gave ~12 % errors and an annoyed one ~35 %.
- **Phone voice recorder app at the highest quality.** Not WhatsApp/Messenger voice notes; they are heavily compressed.
- **Read exactly what is written** in Part A. If you stumble, record that sentence again.
- Don't say personal details (address, phone number, ID numbers) in the free talk.

## Where to put the files

```
recordings/
  RECORDING_SCRIPT.md        the sentences (NN. text). You can replace them with your own; keep the "NN. " format
  part_a/01.m4a ... 30.m4a   one file per sentence, named by its number (m4a, wav, mp3, ogg: all fine)
  free_talk.m4a              Part B, one file
  more/                      Part C long recordings (optional, see 04-build-a-dataset.md)
```

All audio under `recordings/` is git-ignored.

## Check the quality (optional, 1 minute)

With the tools environment ([setup in 02](02-clone-on-your-laptop.md#2-optional-the-tools-environment)):

```bash
.venv/bin/python scripts/data/analyze_audio.py recordings/part_a/*.m4a recordings/free_talk.m4a
```

It prints loudness, noise floor, **SNR** and clipping per file, and flags `NOISY` (SNR < 30 dB), `CLIPPING` and
`QUIET`. Our phone recordings in a quiet room had SNR 55–70 dB; anything above ~35 dB is fine.

## Make the reference clip

**Easiest (no tools):** open `free_talk.m4a` in any audio editor (Audacity, or your phone's trimmer), cut out one
**8–10 s** stretch that sounds most like you, starting and ending at a pause, and save it. Then write down **exactly**
what you say in it, word for word, in Devanagari, even if it ends mid-sentence (`... देश हो तर`).

**Automatic:** `scripts/data/prep_data.py` (see [04](04-build-a-dataset.md#step-1--clean-and-cut)) cuts the free talk at
pauses into 3–12 s pieces (`data/clean/free_talk/ft_000.wav`, …) and writes an ASR draft of each transcript to
`data/clean/free_talk_asr.tsv`. Listen, pick the best piece, and fix its transcript by ear.

Then make it a voice:

```bash
mkdir -p voices/myname
ffmpeg -i my_piece.m4a -ac 1 -ar 24000 voices/myname/ref.wav     # or copy data/clean/free_talk/ft_00N.wav
echo "तपाईंले क्लिपमा बोलेको ठ्याक्कै शब्दहरू" > voices/myname/ref.txt
```

**Which piece to pick.** In our blind test the same voice cloned from a free-talk piece gave clearer, more natural
Nepali than three read sentences stitched together. Pick the piece where you sound most like yourself, with no
laughing, no "umm", and no background sound. Try two or three pieces and compare them (see [06](06-test-and-compare.md)).

Next: [02 – Clone on your laptop](02-clone-on-your-laptop.md) or [03 – Clone on Colab](03-clone-on-colab.md).
