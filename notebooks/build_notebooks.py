"""Generate the Colab notebooks from the real scripts, so the notebooks never drift from the tested code.

  python notebooks/build_notebooks.py        (any Python 3; no packages needed)

Writes notebooks/1_clone_omnivoice_colab.ipynb, 2_clone_voxcpm2_colab.ipynb, 3_finetune_omnivoice_lora_colab.ipynb.
Each notebook is self-contained (the script is embedded with %%writefile), so it works without access to this repo.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
OMNI_COMMIT = "e3c7218"


def src(path):
    return open(os.path.join(PROJ, path), encoding="utf-8").read()


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n")}


def code(text, title=None):
    meta = {"cellView": "form"} if "#@param" in text or "#@title" in text else {}
    return {"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [], "source": text.strip("\n")}


def notebook(cells):
    return {"nbformat": 4, "nbformat_minor": 0,
            "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}},
            "cells": cells}


UPLOAD_REF = r'''
#@title 2. Upload your reference clip (5-12 seconds of YOUR voice)
#@markdown One speaker, no music, no echo. Natural talking works better than reading. Any format (m4a, mp3, wav, ogg).
from google.colab import files
import os, subprocess, soundfile as sf
from IPython.display import Audio, display
up = files.upload()
name = list(up)[0]
os.makedirs(REF_DIR, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", name, "-ac", "1", "-ar", "24000", "-t", "15", f"{REF_DIR}/ref.wav"], check=True)
d = sf.info(f"{REF_DIR}/ref.wav").duration
print(f"reference: {d:.1f} s" + ("  <- longer than 12 s: cut it shorter for best results" if d > 12.5 else "")
      + ("  <- very short: 5-12 s works best" if d < 4 else ""))
display(Audio(f"{REF_DIR}/ref.wav"))
'''

REF_TEXT = r'''
#@title 3. Type EXACTLY what you say in the reference clip
REF_TEXT = ""  #@param {type:"string"}
#@markdown Every word, in Devanagari, as spoken (even half sentences). A wrong transcript is the #1 cause of bad clones.
assert REF_TEXT.strip(), "type the transcript of your reference clip"
open(f"{REF_DIR}/ref.txt", "w", encoding="utf-8").write(REF_TEXT.strip())
print("saved")
'''


def nb_omnivoice():
    return notebook([
        md(f"""
# Clone your voice in Nepali with OmniVoice (free Colab GPU, no training)

For people **without an NVIDIA GPU**. Same tool as `scripts/speak.py` in the repo, running on Colab's free T4.

1. **Runtime → Change runtime type → T4 GPU → Save.**
2. Run the cells in order (▶ on each, or Runtime → Run all, then answer the upload prompt).
3. Cell 2 asks for a **5-12 s clip of your voice**; cell 3 needs its **exact transcript**.
4. Cell 4: type what you want said. Several takes are made; listen and keep the best one.

Model: [k2-fsa/OmniVoice](https://github.com/k2-fsa/OmniVoice) (Apache-2.0), commit `{OMNI_COMMIT}`.
Numbers/dates are turned into Nepali words with [Swar](https://github.com/Naamche-Labs/swar)'s normalizer (MIT).
**Only clone your own voice, or a voice you have permission to use.**
"""),
        code(f'''
#@title 1. Install (about 2 minutes)
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU: Runtime -> Change runtime type -> T4 GPU"
!pip install -q "omnivoice @ git+https://github.com/k2-fsa/OmniVoice.git@{OMNI_COMMIT}" soundfile
!test -d /content/swar || git clone -q --depth 1 https://github.com/Naamche-Labs/swar /content/swar
REF_DIR = "/content/voice"
print("installed")
'''),
        code("%%writefile /content/speak.py\n" + src("scripts/speak.py")),
        code(UPLOAD_REF),
        code(REF_TEXT),
        code(r'''
#@title 4. Type what you want to hear, then run
TEXT = "नमस्कार साथीहरू! आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँछु। अन्त्यसम्म हेर्नुहोला।"  #@param {type:"string"}
TAKES = 3  #@param {type:"integer"}
SPEED = 1.0  #@param {type:"number"}
#@markdown Long text is fine (it is split into sentences). For a whole script, upload a .txt in the next cell instead.
import glob, os, time
from IPython.display import Audio, display
open("/content/text.txt", "w", encoding="utf-8").write(TEXT)
out = f"/content/out/{time.strftime('%H%M%S')}"
speed = "" if SPEED == 1.0 else f"--speed {SPEED}"
!python /content/speak.py /content/text.txt --ref {REF_DIR}/ref.wav --ref-text-file {REF_DIR}/ref.txt --takes {TAKES} {speed} --outdir {out}
for f in sorted(glob.glob(f"{out}/*.wav")):
    print(os.path.basename(f)); display(Audio(f))
'''),
        code(r'''
#@title 5. (optional) A whole script from a .txt file
from google.colab import files
import glob, os
from IPython.display import Audio, display
up = files.upload()
for name in up:
    wav = "/content/out/" + os.path.splitext(name)[0] + ".wav"
    !python /content/speak.py "{name}" --ref {REF_DIR}/ref.wav --ref-text-file {REF_DIR}/ref.txt --out "{wav}"
    display(Audio(wav))
'''),
        code(r'''
#@title 6. Download everything you made (zip)
!cd /content && zip -q -r my_voice_outputs.zip out
from google.colab import files
files.download("/content/my_voice_outputs.zip")
'''),
    ])


def nb_voxcpm():
    return notebook([
        md("""
# Clone your voice in Nepali with VoxCPM2 + a Nepali LoRA (free Colab T4)

VoxCPM2 (OpenBMB, 2B parameters) needs ~6 GB of GPU memory, so it doesn't fit a 4 GB laptop; it fits Colab's T4.
VoxCPM2 itself has no Nepali, so this also tries the community Nepali adapters from
[ampixa/voxcpm2-nepali](https://huggingface.co/ampixa/voxcpm2-nepali) (Apache-2.0):

| system | what it is |
|---|---|
| `stock` | VoxCPM2 as released (reads Devanagari via Hindi) |
| `run1` | + Nepali LoRA trained on ~47 h (IndicVoices-R). In our test: closest pace on paper |
| `run2` | + Nepali LoRA trained on ~152 h. In our test: more pronunciation errors than run1 |

Speed on a T4: ~2.3 s of computing per second of speech (first run also downloads ~5 GB).

**Honest note:** in our blind listening test the speaker rejected all three versions and kept OmniVoice
(notebook 1). Voices differ, so it's worth a try, but start with notebook 1.

1. **Runtime → Change runtime type → T4 GPU.** 2. Run the cells in order. 3. Listen, then download.
**Only clone your own voice, or a voice you have permission to use.**
"""),
        code("""
#@title 1. Check the GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU: Runtime -> Change runtime type -> T4 GPU"
REF_DIR = "/content/voxin"
"""),
        code("%%writefile /content/voxcpm2_clone.py\n" + src("training/voxcpm2_clone.py")),
        code(UPLOAD_REF),
        code(REF_TEXT),
        code(r'''
#@title 4. What should it say? One line = one audio file
LINES = """
नमस्कार साथीहरू! म फेरि आएँ तपाईंहरूको सामु एउटा नयाँ भिडियो लिएर।
तपाईंलाई के लाग्छ, पैसा ठूलो कि खुसी? कमेन्टमा आफ्नो विचार अवश्य लेख्नुहोला।
"""
SYSTEMS = "run1"  #@param ["run1", "stock", "run2", "stock,run1,run2"]
TAKES = 2  #@param {type:"integer"}
#@markdown Write numbers as words (पच्चिस हजार, not 25000). First run: ~5 min of downloads.
lines = [l.strip() for l in LINES.splitlines() if l.strip()]
with open(f"{REF_DIR}/lines.tsv", "w", encoding="utf-8") as f:
    for i, l in enumerate(lines, 1):
        f.write(f"line{i:02d}\t{l}\n")
!rm -rf /content/vox_out /content/vox_out.zip
!SYSTEMS={SYSTEMS} SEEDS={TAKES} python /content/voxcpm2_clone.py
'''),
        code(r'''
#@title 5. Listen
import glob, os
from IPython.display import Audio, display
for f in sorted(glob.glob("/content/vox_out/*/*.wav")):
    print(f.split("/")[-2], os.path.basename(f)); display(Audio(f))
'''),
        code(r'''
#@title 6. Download (zip)
from google.colab import files
files.download("/content/vox_out.zip")
'''),
    ])


def nb_finetune():
    return notebook([
        md(f"""
# Fine-tune OmniVoice on your own Nepali recordings (LoRA, free Colab T4, ~41 min)

**Try zero-shot first** (`1_clone_omnivoice_colab.ipynb`). In our project, 23 minutes of recordings were *not* enough:
the fine-tuned voice sounded worse to the speaker than zero-shot cloning. Fine-tune when you have **lots of clean,
natural speech** (an hour or more), or to experiment.

1. Build `data/dataset.zip` on your computer with `scripts/data/build_dataset.py --zip`
   (see `docs/tutorial/04-build-a-dataset.md`). Any zip with `train.jsonl`, `dev.jsonl` and `wavs/` works.
2. **Runtime → Change runtime type → T4 GPU.**  3. Run the cells in order; cell 2 asks for the zip.
4. Keep the tab open. If an "Are you still there?" box appears, tick it.
5. Listen in cell 5, then try your adapter in cell 6 or download it (cell 7, ~100 MB per checkpoint).

Settings: LoRA r16 / alpha 32 on all attention+MLP layers, audio embeddings/heads fully trained, lr 1e-4, fp16,
2048 tokens per batch (4096 ran out of memory on a T4), 2000 steps, checkpoint every 250 steps.
OmniVoice commit `{OMNI_COMMIT}`.
"""),
        code("""
#@title 1. Check the GPU
!nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU: Runtime -> Change runtime type -> T4 GPU"
"""),
        code(r'''
#@title 2. Upload your dataset zip (data/dataset.zip)
from google.colab import files
import zipfile, os
up = files.upload()
name = list(up)[0]
os.makedirs('/content/dataset', exist_ok=True)
zipfile.ZipFile(name).extractall('/content/dataset')
print(name, '->', len(os.listdir('/content/dataset/wavs')), 'clips')
'''),
        code("%%writefile /content/train.py\n" + src("training/omnivoice_lora_train.py")),
        code(r'''
#@title 3. Train (about 41 minutes for 2000 steps on a T4)
STEPS = 2000  #@param {type:"integer"}
import os
os.environ.update(WORK='/content/work', INPUT_GLOB='/content/dataset/**/train.jsonl', GPUS='0', STEPS=str(STEPS))
!python /content/train.py
'''),
        code(r'''
#@title 4. Eval losses (lower is better, but only 10 clips: noisy. Decide by ear)
!cat /content/work/out/eval_losses.txt
'''),
        code(r'''
#@title 5. Listen: base model vs each checkpoint (talk = free-talk reference, read = read-sentence reference)
import glob, os
from IPython.display import Audio, HTML, display
for d in sorted(glob.glob("/content/work/out/samples/*"), key=lambda p: -1 if p.endswith("base") else int(p.rsplit("-", 1)[1])):
    display(HTML(f"<h3>{os.path.basename(d)}</h3>"))
    for f in sorted(glob.glob(f"{d}/*.wav"))[:4]:
        print(os.path.basename(f)); display(Audio(f))
'''),
        code("%%writefile /content/speak.py\n" + src("scripts/speak.py")),
        code(r'''
#@title 6. Say anything with your fine-tuned voice (pick a checkpoint)
CHECKPOINT = 2000  #@param {type:"integer"}
TEXT = "नमस्कार साथीहरू! आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँछु।"  #@param {type:"string"}
import json, glob, time
from IPython.display import Audio, display
rows = [json.loads(l) for l in open("/content/dataset/train.jsonl", encoding="utf-8")]
ref = next((r for r in rows if r["id"] == "talk_003"), None) or next((r for r in rows if r["id"].startswith("talk_")), rows[0])
open("/content/ref.txt", "w", encoding="utf-8").write(ref["text"])
open("/content/text.txt", "w", encoding="utf-8").write(TEXT)
ref_wav = "/content/dataset/" + ref["audio_path"]
out = f"/content/out/ft{CHECKPOINT}_{time.strftime('%H%M%S')}"
!test -d /content/swar || git clone -q --depth 1 https://github.com/Naamche-Labs/swar /content/swar
!python /content/speak.py /content/text.txt --ref "{ref_wav}" --ref-text-file /content/ref.txt --lora /content/work/out/adapters/checkpoint-{CHECKPOINT} --takes 2 --outdir {out}
for f in sorted(glob.glob(f"{out}/*.wav")):
    display(Audio(f))
'''),
        code(r'''
#@title 7. Download: samples + logs first (small), then one checkpoint at a time (~100 MB each)
CHECKPOINT = 2000  #@param {type:"integer"}
#@markdown One big download (800 MB) stalled in the browser; one ~100 MB zip per checkpoint works.
from google.colab import files
!cd /content/work && zip -q -r /content/part_samples.zip out/samples out/train.log out/eval_losses.txt
files.download('/content/part_samples.zip')
!cd /content/work && rm -f /content/part_ck*.zip && zip -q -r /content/part_ck{CHECKPOINT}.zip out/adapters/checkpoint-{CHECKPOINT}
files.download(f'/content/part_ck{CHECKPOINT}.zip')
'''),
    ])


def main():
    for name, nb in (("1_clone_omnivoice_colab.ipynb", nb_omnivoice()),
                     ("2_clone_voxcpm2_colab.ipynb", nb_voxcpm()),
                     ("3_finetune_omnivoice_lora_colab.ipynb", nb_finetune())):
        for c in nb["cells"]:                       # Jupyter stores source as a list of lines
            c["source"] = c["source"].splitlines(keepends=True)
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
            json.dump(nb, f, ensure_ascii=False, indent=1)
            f.write("\n")
        print("wrote", name)


if __name__ == "__main__":
    main()
