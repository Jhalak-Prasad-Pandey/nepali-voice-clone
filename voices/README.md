# voices/

A **voice** is a folder here that `scripts/speak.py` can clone from:

```
voices/
  <name>/
    ref.wav      5-12 s of the person talking: one speaker, no music, no echo (any sample rate; mono preferred)
    ref.txt      the EXACT words spoken in ref.wav, in Devanagari (one line)
    lora/        optional: a fine-tuned LoRA adapter (adapter_config.json + adapter_model.safetensors)
```

```bash
.venv-omni/bin/python scripts/speak.py --list-voices
.venv-omni/bin/python scripts/speak.py "नमस्ते!" --voice <name>      # --voice can be left out if there is only one
```

Tips for a good `ref.wav` (it matters more than any setting):
- **Natural talking beats reading.** In our blind test a free-talk clip gave clearer, more natural Nepali than
  three read sentences joined together.
- Cut it at a pause, not mid-word. 8-10 s is a sweet spot; over ~15 s gets slower and not better.
- The transcript must match word for word, including half-finished sentences (`... देश हो तर`).
- Convert anything with: `ffmpeg -i in.m4a -ac 1 -ar 24000 voices/<name>/ref.wav`

The voice folders themselves are **git-ignored**: a clean voice clip is enough for anyone to clone that voice.
