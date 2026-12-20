# Research and original plan (2026-12-19)

> This is the plan as written on day 1, kept for the record. Things changed: OmniVoice (not Swar) won the blind test,
> training ran on Colab (the Kaggle job never left the queue), and the fine-tune lost to zero-shot cloning.
> See [case-study.md](case-study.md) for what actually happened, and [tutorial/](tutorial/README.md) for how to do it.

## Hardware (this laptop)
- i5-12500H, 16 GB RAM, **RTX 3050 Mobile, 4 GB VRAM**, about 58 GB free disk
- 4 GB VRAM is enough for **inference** of a model of about 300–500M parameters. It is **not** enough to fine-tune one comfortably.

## Model research — which can clone a voice in Nepali?

| Model | Nepali? | Clone from | Open benchmark (CER ↓ / voice match ↑) | Fits 4 GB? | License |
|---|---|---|---|---|---|
| **Swar** (Naamche Labs, F5-TTS/IndicF5) | Yes, native, plus Nepali-English mix | 5–30 s | **4.72 % / 0.697 (#1)** | Yes (336M, fp32 ≈ 1.35 GB) | code MIT, weights CC BY-SA 4.0 |
| OmniVoice (k2-fsa) | Yes (600+ languages) | 3–10 s | 5.08 % / 0.683 (#2) | Likely | Apache-2.0 |
| IndicF5 (AI4Bharat) | Yes | 5–10 s | 8.30 % / 0.669 (#3) | Yes | MIT |
| Chatterbox Multilingual (official) | **No.** Its 23 languages include Hindi but not Nepali | — | — | — | MIT |
| Chatterbox Nepali community fine-tunes (chatterbox-np, Imbatmann) | Yes, epoch-20 checkpoint | 5–10 s | not benchmarked | Tight (~3 GB base) | MIT; upstream retired Aug 2026 |
| XTTS-v2 Nepali fine-tunes | Yes | 6 s | not benchmarked | Yes | Coqui CPML (non-commercial) |

Benchmark: Naamche-Labs/nepali-voice-cloning-bench (FLEURS Nepali, v1.1, 2026-10-29). Caveat: Naamche Labs makes Swar
and built this benchmark, though the audio and scorer are public. Real human recordings score 10.3 % CER there, because
the ASR used for scoring isn't perfect.

**Decision:** Primary is **Swar**. Backup and comparison is **OmniVoice**. Chatterbox stays an option (it doesn't support
Nepali officially, and the community checkpoints are early).

## Steps

### Phase 0 — Setup (Claude) ✅ in progress
- `.venv` (Python 3.11, torch 2.7.1 + CUDA 12.6, f5-tts 1.1.22)
- Swar weights → `models/swar/podvoices_ema.pt` + `vocab.txt`
- Swar code (Nepali text normalizer + chunker) → `../_thirdparty/swar`

### Phase 1 — Record your voice (YOU)
- Follow `recordings/RECORDING_SCRIPT.md`: 30 short sentences and 1–2 minutes of free talk.

### Phase 2 — Zero-shot cloning, no training (Claude)
- Clean and convert the recordings to 24 kHz mono, trim silence, normalize loudness.
- Pick the best 6–12 s reference clip with its exact transcript.
- Generate test sentences with Swar → `outputs/`. Also try OmniVoice and compare.
- You listen and rate them. Then we tune: reference clip, speed, CFG, multiple takes with automatic picking.
- Build a simple script or web UI: type Nepali text → get a WAV in your voice.

### Phase 3 — Fine-tune for a near 1:1 clone (only if Phase 2 isn't close enough)
- Needs 30–60 min of your clean speech with transcripts.
- Training doesn't fit in 4 GB VRAM, so it runs on **Kaggle through its official CLI** (`kaggle` is installed in `.venv`).
  Free tier: about 30 GPU hours/week, T4 x2 or P100 (16 GB), up to 12 h per run.
  Colab has no official headless API, so Kaggle is the route.
- Flow: recordings → private Kaggle dataset → GPU notebook pushed by CLI (F5-TTS fine-tune from Swar's checkpoint) →
  status polled → fine-tuned checkpoint downloaded → run **locally** on this laptop.
- You set up: a Kaggle account with phone verification (needed for GPU and internet), and the API token in `~/.kaggle/kaggle.json`.
- Zero-shot (Phase 2) runs first on the same recordings as a free baseline, so we can hear whether fine-tuning helped.

## Ethics
This is your own voice, with your consent. Swar asks users not to impersonate others. Some models watermark their output; Chatterbox uses PerTh.
