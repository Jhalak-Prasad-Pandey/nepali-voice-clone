# 04 – Build a dataset (only for fine-tuning)

Skip this unless zero-shot cloning ([02](02-clone-on-your-laptop.md)/[03](03-clone-on-colab.md)) really isn't
good enough **and** you have a lot of clean speech. A fine-tuning dataset is many short clips (1–12 s), each with
its **exact** transcript. Wrong transcripts teach the model wrong pronunciations, so most of the work here is checking.

Needs the tools environment: `bash setup/install_tools.sh` (Kriti Nepali ASR, ~470 MB). Everything runs on CPU too.

## How much speech?

| Amount | What to expect |
|---|---|
| < 10 min | not worth it. Zero-shot will sound better |
| ~23 min (our dataset) | trains fine and moves pace and pitch toward yours, but to the speaker's ear it sounded **worse** than zero-shot |
| 1 h + | where fine-tuning usually starts to pay off. Untested here |

**Natural speech matters more than read speech.** The clone learns how you talk from the data. Long read-aloud
stories teach a "reading" voice.

## The pipeline

```
recordings/part_a/NN.*, free_talk.*                 recordings/more/*.m4a (long drafts) + data/scripts/*.txt
        │                                                     │
        ▼ scripts/data/prep_data.py                           ▼ scripts/data/prep_more.py → align_drafts.py
data/clean/part_a/NN.wav (+ script text)            data/clean/more_clips/*.wav + more_clips.tsv
data/clean/free_talk/ft_NNN.wav (+ ASR drafts)
        │   you: correct data/transcripts/free_talk.tsv, list bad clips in data/transcripts/exclude.txt
        ▼ scripts/data/build_dataset.py --zip
data/dataset/{train,dev}.jsonl + wavs/   and   data/dataset.zip  (upload this to Colab)
```

## Step 1 – Clean and cut

```bash
.venv/bin/python scripts/data/prep_data.py
```

- `recordings/part_a/NN.*` → `data/clean/part_a/NN.wav`: decoded to 24 kHz mono, silence trimmed (40 dB, 0.15 s
  padding kept), loudness set to -20 dB RMS on voiced frames with peaks under -1 dB.
- `recordings/free_talk.*` → cut at pauses into 3–12 s pieces `data/clean/free_talk/ft_NNN.wav`.
- **Read-back check.** Kriti ASR transcribes every clip. For read sentences it prints the CER against the script and
  flags `<-- CHECK` above 15 %: you probably read a different word, or the file belongs to another number.
  Listen to those clips. Exclude them, or record them again.
- Writes `data/clean/metadata.csv` (everything) and `data/clean/free_talk_asr.tsv` (ASR drafts).

## Step 2 – Correct the free-talk transcripts (by ear)

Copy `data/clean/free_talk_asr.tsv` to `data/transcripts/free_talk.tsv` (git-ignored), then play each `ft_NNN.wav` and fix its
line. Keep the words **exactly as spoken**, including repetitions and half sentences, and fix only the spelling. ASR
drafts are typically 80–90 % right; the errors are in names, endings (`ँ`, `ं`) and long/short vowels. Delete the lines
of pieces you don't want: personal details, laughing, mumbling. The format is shown in `data/transcripts/free_talk.example.tsv`.

## Step 3 (optional) – Long draft recordings → clean clips

If you have long takes (stories, video narrations) **and their script**, `align_drafts.py` cuts out the good parts,
even when the take has restarts, repeated sentences and mistakes:

1. Put the recordings in `recordings/more/`, and the script as plain text in `data/scripts/<name>.txt`
   (one sentence per line, `#` lines are comments; see `data/scripts/story1.example.txt`). Where you know you said it differently in different takes, write
   `{variant1|variant2}`. The aligner picks the one that matches each take.
2. List the files in `data/scripts/drafts.tsv` (copy `drafts.example.tsv`): `file<TAB>slug<TAB>script` (slug = a short id like `ep1_d1`).
3. Run:

```bash
.venv/bin/python scripts/data/prep_more.py      # cut + ASR every draft (data/clean/more/, more_kriti.tsv)
.venv/bin/python scripts/data/align_drafts.py   # align to the script → data/clean/more_clips/*.wav + more_clips.tsv
```

How the alignment works:
- Each draft is cut into phrases at every short pause, and Kriti transcribes each phrase.
- Each phrase is located in the script by fuzzy alignment on a spelling-tolerant "skeleton" (long/short vowels,
  श/ष/स, ब/व etc. merged), with a mild preference for continuing where the previous phrase ended.
- A **restart** (a phrase whose words are said again by a later good phrase) is dropped, keeping the last good
  take, and so are phrases with internal repetition or a poor match.
- Consecutive phrases are merged into 1.2–12 s clips. The text is the *script's* words, so spelling is correct.
- Every clip is read back once more; clips above 20 % CER are dropped.

From 12 drafts (4 stories) this gave 206 clips, 20.7 minutes, with a median CER of 7.4 %. Read the printed summary,
listen to some random clips, and add any bad ones to `exclude.txt`.

## Step 4 – Build

```bash
.venv/bin/python scripts/data/build_dataset.py --zip
```

```
dataset: 239 clips, 23.0 min  (train 229, dev 10)
  read                     29 clips   1.7 min
  story1                  108 clips  11.7 min
  ...
  clip length: min 1.2s  median 4.8s  max 12.2s
wrote data/dataset.zip (48 MB)
```

- `data/transcripts/exclude.txt` (format: `exclude.example.txt`): ids to leave out, one per line, with the reason after `#` (e.g. `read_17  # misread`).
- `train.jsonl` / `dev.jsonl` lines look like
  `{"id": "read_01", "audio_path": "wavs/read_01.wav", "text": "...", "language_id": "npi"}` (OmniVoice format);
  `metadata.csv` is `audio_file|text` (F5-TTS/Swar format), for trying other trainers.
- The 10 dev clips (fixed random seed) are held out to compute the eval loss.

**Privacy:** `data/clean/`, `data/dataset/`, the zip, your transcripts and your scripts are all git-ignored. If you use Kaggle instead of Colab,
upload the dataset as **private**.

Next: [05 – Fine-tune on Colab](05-fine-tune-on-colab.md).
