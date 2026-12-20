# 05 – Fine-tune OmniVoice on Colab (LoRA, free T4, ~41 minutes)

Fine-tuning trains a small **LoRA adapter** (~100 MB) on your dataset. Training needs ~10+ GB of GPU memory, so it
runs on Colab's free T4 (16 GB). The adapter then runs anywhere OmniVoice runs, including the 4 GB laptop.

> **Be honest with yourself first.** In this project, the fine-tuned voice (23 minutes of data) sounded *worse* to
> the speaker than plain zero-shot cloning, even though it did move pace and pitch toward the speaker's own. The automatic scores
> agreed: timbre similarity dropped from 0.81–0.83 to 0.73–0.83. Fine-tune if you have much more natural speech, or
> to learn. Then compare blind ([06](06-test-and-compare.md)).

## Run it

1. Build `data/dataset.zip` ([04](04-build-a-dataset.md)).
2. Open `notebooks/3_finetune_omnivoice_lora_colab.ipynb` in Colab ([how](03-clone-on-colab.md#open-a-notebook-in-colab)),
   then **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order. Cell 2 asks for the zip. Cell 3 trains; keep the tab open and tick "Are you still
   there?" if it appears.
4. Cell 4: eval losses. Cell 5: **listen** to the base model vs checkpoints 500/1000/1500/2000 on six test sentences.
   Cell 6: say anything with a checkpoint.
5. Cell 7: download the samples, then **one checkpoint at a time** (~100 MB each; change `CHECKPOINT` and re-run).
   One 800 MB download stalled in the browser; ~100 MB parts worked every time.

What the training script ([`training/omnivoice_lora_train.py`](../../training/omnivoice_lora_train.py)) does:

| Stage | Time on T4 |
|---|---|
| install OmniVoice `e3c7218` with `[lora]` | ~2 min |
| audio → tokens (Higgs audio tokenizer, 8 codebooks) | ~1.5 min |
| 2000 LoRA steps, a checkpoint every 250 | ~33 min (~1.4 steps/s) |
| test samples: base + 4 checkpoints × 2 references × 6 sentences | ~5 min |

## Settings (and why)

| Setting | Value | Note |
|---|---|---|
| LoRA | r 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down | `LORA_R=` to change |
| also trained | `audio_embeddings`, `audio_heads` (full) | this is why an adapter is ~100 MB |
| trainable | 26.9 M of 639 M parameters (4.2 %) | |
| lr | 1e-4, 5 % warmup, weight decay 0.01 | `LR=` |
| batch | **2048 audio tokens**, max 16 clips | 4096 ran out of memory at step ~318 on a T4 |
| precision | fp16, no tf32 | the T4 has no bf16 |
| steps | 2000 (~57 passes over 23 min of audio) | `STEPS=` in cell 3 |
| memory | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` | avoids fragmentation OOMs |

## Use the adapter

On Colab: cell 6. On your laptop: unzip `part_ckNNNN.zip` into `colab/results/` and run

```bash
.venv-omni/bin/python scripts/speak.py "..." --lora colab/results/out/adapters/checkpoint-2000
# or make it part of a voice: copy the checkpoint folder to voices/<name>/lora/
```

Loading merges the adapter into the model (`omnivoice.utils.lora.load_lora_adapter`), so it runs at the same
speed and memory as the base model (~2.1 GB VRAM).

## Our training curve

Eval loss on the 10 held-out clips:

| step | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 |
|---|---|---|---|---|---|---|---|---|
| eval loss | 4.66 | 4.06 | 4.02 | 4.66 | 4.42 | 4.41 | 3.53 | 3.49 |

Ten clips make this very noisy. Don't pick a checkpoint by loss: listen. Local scoring of the cloud samples
(`scripts/eval/score_ckpts.py`) and what we learned are in the [case study](../case-study.md#4-lora-fine-tune).

## Kaggle instead of Colab

`training/omnivoice_lora_train.py` also runs as a Kaggle script kernel (2× T4, 30 GPU-hours/week free, needs a
phone-verified account). `training/kaggle/` has the kernel and dataset metadata: put your own username in the `id`
fields, copy `dataset-metadata.json` into `data/dataset/` and upload it as a **private** dataset
(`kaggle datasets create -p data/dataset`), then `cp training/omnivoice_lora_train.py training/kaggle/train_kernel.py`
and `kaggle kernels push -p training/kaggle`. The script's defaults (`/kaggle/working`, 2 GPUs) are for Kaggle. In our case the free
T4 queue never started the job, so Colab was faster.
