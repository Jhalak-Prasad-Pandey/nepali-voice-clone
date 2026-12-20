# 06 – Test and compare (fairly)

Your ears decide, but ears are easy to fool. A label like "fine-tuned" makes it sound better; the louder clip sounds
better; the first clip sets the bar. So every comparison in this project was a **blind A/B test**, backed by three
automatic numbers.

## The blind test recipe

1. Generate the **same lines** with each option (model, reference clip, checkpoint): same text, 2+ takes each.
2. For each option keep its best take per line. That's lowest pronunciation error, and among takes within 3 points
   of it, the most similar voice. (`common.best_take`.)
3. Bring every take to the **same loudness**.
4. Make one file per option: **your real voice first** (as the anchor), then all the lines.
5. Shuffle the options into `option_1 … option_N` with a fixed seed, and write the key to `_key.txt`. Don't open it.
6. Listen to all of them, maybe on two different days. Pick the best and the worst. Then open the key.

`scripts/eval/vox_compare.py` does steps 2–5 for any set of systems:

```bash
# one folder per option in outputs/vox_compare/, e.g. two different reference clips with speak.py:
.venv-omni/bin/python scripts/speak.py --batch examples/test_lines.tsv --takes 2 --voice a --outdir outputs/vox_compare/a
.venv-omni/bin/python scripts/speak.py --batch examples/test_lines.tsv --takes 2 --voice b --outdir outputs/vox_compare/b
#   (VoxCPM2 takes from notebook 2 work too: unzip them there, they are named <line>_s<seed>.wav)
.venv/bin/python scripts/eval/vox_compare.py examples/test_lines.tsv
#   -> outputs/vox_compare/option_N.wav, by_line/<line>__option_N.wav, _key.txt, _heard.tsv
```

`examples/test_lines.tsv` has six lines with different jobs: a YouTube intro, casual chat with exclamations, a
question, numbers, English tech words, and a 25 s story. Use your own lines, the way you'll really use the voice.

## The three automatic numbers

| Number | Tool | Meaning | Good |
|---|---|---|---|
| **CER** (pronunciation) | Kriti Nepali ASR reads the audio back; edit distance on letters vs the text | lower = clearer | < 6 % (real speech: 4–10 %) |
| **sim** (timbre) | ECAPA speaker embedding, cosine to the centroid of your real clips | higher = sounds like you | your own clips: ~0.83 |
| **prosody** (style) | pitch median (Hz), pitch range (semitones, 10–90 %), pace (letters/s) | closer to your real values | |

```bash
.venv/bin/python scripts/eval/prosody_stats.py --wavs outputs/vox_compare examples/test_lines.tsv
.venv/bin/python scripts/eval/score_ckpts.py colab/results/out      # fine-tune samples: CER + sim + listen.html
.venv/bin/python scripts/eval/prosody_stats.py colab/results/out
```

What the numbers can't tell you:
- **sim is saturated.** Every decent clone scores 0.78–0.84, and it can't hear accent or way of speaking. A
  "Hindi-like" Swar clone scored 0.87.
- **CER punishes spelling variants** (ई/इ, ँ). Kriti also mishears real speech, so differences under ~2 points are noise.
- **Prosody numbers** describe style, but "closer" isn't always "better". Too flat a range sounds robotic.

So: use the numbers to **throw out** clearly broken options and to explain what you hear; choose by ear.

## Other evaluation scripts

| Script | Compares |
|---|---|
| `scripts/eval/zeroshot_eval.py` | Swar zero-shot with 3 different read-sentence references (needs `WITH_SWAR=1` setup) |
| `scripts/eval/blind_compare.py` | any systems in `outputs/compare/` (`<system>_<NN>_s<seed>.wav` + `tests.txt`) |
| `scripts/eval/score_ckpts.py` | fine-tune checkpoints: per-model CER/sim table + an HTML listening page |
| `scripts/eval/local_samples.py` | renders the cloud test samples locally for any checkpoint |

## What we found

See the [case study](../case-study.md#what-the-numbers-said). In short: OmniVoice zero-shot with a free-talk
reference had the clearest pronunciation and closest timbre. VoxCPM2 + Nepali LoRA run1 had the closest pace and
melody on paper. By ear the speaker picked OmniVoice zero-shot both times, rejecting the fine-tune and every VoxCPM2 version.
