# Case study: cloning one person's voice in Nepali on a 4 GB laptop

What we did, in order, with every measurement. The tutorial ([docs/tutorial](tutorial/README.md)) is the
"how"; this is the "what happened". Dates are December 2026.

## 0. Goal and constraints

- **Goal:** type Nepali text → hear it in the owner's own voice, for YouTube narration. It should sound like them:
  voice, accent, and way of talking.
- **Hardware:** i5-12500H, 16 GB RAM (often full), **RTX 3050 Mobile, 4 GB VRAM**. Enough to *run* a 0.3–0.6 B model,
  not to train one. Training: free Google Colab T4 (16 GB). A Kaggle kernel was prepared but never left the queue.

## 1. Choosing a model

From the open benchmark [Naamche-Labs/nepali-voice-cloning-bench](https://huggingface.co/datasets/Naamche-Labs/nepali-voice-cloning-bench)
(FLEURS Nepali; CER ↓ / speaker similarity ↑): **Swar** 4.72 % / 0.697, **OmniVoice** 5.08 % / 0.683, IndicF5
8.30 % / 0.669. Chatterbox multilingual, the first idea, has **no Nepali**. VoxCPM2 has no Nepali either, but a
community LoRA exists (`ampixa/voxcpm2-nepali`). Notes: [research.md](research.md).

## 2. Recordings

- 30 read sentences (one phone file each) + ~2 min of free talk. SNR 55–70 dB; no re-recording needed.
- Later: **12 long story drafts** (4 stories, with restarts, repeats and mistakes, no scripts). The canonical scripts
  were written by hand from ASR plus listening (`data/scripts/*.txt`, with `{a|b}` variants), then the drafts were
  force-aligned to them (`scripts/data/align_drafts.py`).

## 3. Zero-shot

| Try | Result |
|---|---|
| Swar, read-sentence reference | the speaker: "70–80 % like me, but Hindi-like, a different tone, robotic". ECAPA sim 0.87 (high), so the problem was **accent and prosody, not timbre** |
| Blind test: {Swar, OmniVoice} × {read reference, free-talk reference} | the speaker picked **OmniVoice + free-talk reference** (clip `ft_003`, 9.5 s) for clear pronunciation |

Lesson: the **reference style** (natural talk vs reading) mattered as much as the model.

## 4. LoRA fine-tune

Dataset: **239 clips, 23.0 min** (29 read sentences, 4 free-talk pieces, 206 story clips; median clip 4.8 s;
229 train / 10 dev). OmniVoice LoRA r16 on Colab T4. Run 1 ran out of memory at step ~318 (4096 tokens per batch);
run 2 (2048 tokens, expandable segments) completed **2000 steps in ~41 min**.

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 |
|---|---|---|---|---|---|---|---|---|
| eval loss | 4.66 | 4.06 | 4.02 | 4.66 | 4.42 | 4.41 | 3.53 | 3.49 |

Cloud test samples, scored locally (`scripts/eval/score_ckpts.py`; 6 sentences × 2 reference styles; own-voice ceiling 0.827):

| model | read CER % | read sim | talk CER % | talk sim |
|---|---|---|---|---|
| base (zero-shot) | 4.3 | **0.831** | 4.0 | 0.814 |
| ckpt 500 | **3.7** | 0.772 | **3.8** | 0.802 |
| ckpt 1000 | 4.9 | 0.730 | 5.0 | 0.807 |
| ckpt 1500 | 4.6 | 0.751 | 4.8 | **0.827** |
| ckpt 2000 | 4.7 | 0.764 | 4.8 | 0.804 |

Prosody (`scripts/eval/prosody_stats.py`): the speaker's real voice is 158 Hz, range 8.2 semitones, 13.5 letters/s.
Base with the talk reference: 154 Hz / 13.9 st / 10.2 /s. ckpt 500 with the read reference: 158 / 8.4 / 12.4. **Training
moved pace and melody toward the real voice.**

**Verdict by ear:** the fine-tuned voice was "worse, much worse than the cloned one" (zero-shot). Our reading: 23
minutes, mostly read-aloud stories, taught a reading style, and timbre drifted (sim 0.73–0.77 with the read reference).
Weak spots seen on new lines: `पच्चीस` → `पच`, and an occasional "उ"-like onset at sentence starts.

## 5. The bigger model: VoxCPM2 on Colab

VoxCPM2 (2 B, bf16) doesn't fit 4 GB, but runs on a T4: **~5.8 GB peak, ~2.0–2.4 s of compute per second of
speech** (no `torch.compile`). Three systems × 6 new lines (`examples/test_lines.tsv`) × 2 takes, same reference
(`ft_003` + transcript), compared with the zero-shot OmniVoice winner (`training/voxcpm2_clone.py`,
`scripts/eval/vox_compare.py`). Best take per line, then averaged:

### What the numbers said

| system | CER % ↓ | sim ↑ | pitch Hz | range st | letters/s |
|---|---|---|---|---|---|
| **the speaker's real voice** | | (0.83) | 158 | 8.2 | 13.5 |
| OmniVoice zero-shot (winner so far) | **5.8** | **0.842** | 159 | 12.7 | 10.3 |
| VoxCPM2 stock | 7.8 | 0.794 | 147 | 5.5 | 12.8 |
| VoxCPM2 + Nepali LoRA run1 (~47 h) | 7.5 | 0.781 | 149 | **7.2** | **13.2** |
| VoxCPM2 + Nepali LoRA run2 (~152 h) | 9.2 | 0.803 | 150 | 12.1 | 13.6 |

(Prosody here is the median over both takes; the speaker's values come from every 4th dataset clip.)

- OmniVoice: clearest pronunciation and closest timbre, but **~24 % slower** than the speaker and more sing-song.
- VoxCPM2 run1: **pace and melody closest** to the real voice, but ~1.7 points more pronunciation errors and a
  slightly lower voice. The add-on trained on more data (run2) was worse on pronunciation.
- **Verdict by ear (blind):** the speaker rejected all three VoxCPM2 versions ("so bad, I don't like that at all").
  **OmniVoice zero-shot + free-talk reference is the final choice.** The pace and melody numbers that favoured
  VoxCPM2 run1 did not carry over to the ear: another case where only listening decides.

## 6. Speed and memory (measured)

| | where | VRAM | compute per 1 s of speech |
|---|---|---|---|
| OmniVoice zero-shot | RTX 3050 4 GB, fp16, codec on CPU | 1.96 GB | 0.72–1.02 s |
| OmniVoice + LoRA (merged) | same | 2.1 GB | 1.1–1.6 s (older script; chunk-level seeds) |
| OmniVoice | CPU only (i5-12500H) | 0 | ~18 s |
| VoxCPM2 (± LoRA) | Colab T4, bf16 | ~5.8 GB | 2.0–2.4 s |
| LoRA training | Colab T4, fp16 | ~12 GB+ | 41 min for 2000 steps |

## 7. Lessons

1. **Try zero-shot with several references before training anything.** A natural-talk reference beat a read one,
   and the small 0.6 B zero-shot model beat both a fine-tune and a 2 B model with a 152 h Nepali add-on.
2. **Measure three things** (pronunciation, timbre, prosody), and **decide blind, by ear**. Timbre similarity was
   saturated in every test, and it ranked a "Hindi-sounding" clone highest.
3. **Small fine-tunes can hurt.** 23 minutes were enough to shift style, but not enough to beat zero-shot.
4. **Exact transcripts** for references and training clips. The aligner (restart removal, variant choice) saved hours.
5. **Free GPUs work** with care: fp16 on a T4, 2048-token batches, ~100 MB downloads, one model per process.
6. Keep voice data private: no audio, voice folders or adapters in git.

## 8. Ideas not tried yet

- 30–60 minutes of **natural** speech (talking, not reading), then fine-tune again.
- Swar (F5-TTS) fine-tuning on the same dataset; VoxCPM2 LoRA training on the speaker's own data (needs a bigger GPU).
- A number/word respelling list for the words the model slurs, and automatic best-of-N takes using the ASR check.
- A small web UI around `speak.py`.
