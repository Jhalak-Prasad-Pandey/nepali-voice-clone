"""Shared paths and helpers for the data-prep and evaluation scripts (run them with the `.venv` environment).

Everything that more than one script needs lives here, so each script stays short:
  PROJ, SWAR, KRITI_DIR      project / Swar source / Kriti ASR model folders
  normalize(text)            Swar's Nepali text normalizer (numbers -> words, etc.)
  letters(), cer()           character error rate on Devanagari letters only
  kriti()                    Kriti Nepali ASR (ONNX) for read-back checks
  SpeakerSim                 ECAPA speaker embeddings + similarity to your real voice
  script_lines()             the numbered sentences in recordings/RECORDING_SCRIPT.md
"""
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
SWAR = os.environ.get("SWAR_SRC") or next(
    (d for d in (os.path.join(PROJ, "third_party", "swar"), os.path.join(os.path.dirname(PROJ), "_thirdparty", "swar"))
     if os.path.isdir(d)), os.path.join(PROJ, "third_party", "swar"))
KRITI_DIR = os.environ.get("KRITI_ONNX", os.path.join(PROJ, "models", "swar", "kriti_onnx"))
CLEAN = os.path.join(PROJ, "data", "clean")
DATASET = os.path.join(PROJ, "data", "dataset")
SR = 24000

if not os.path.isdir(os.path.join(SWAR, "frontend")):
    sys.exit(f"Swar source not found at {SWAR}. Run setup/install_tools.sh or set SWAR_SRC=/path/to/swar")
for p in (os.path.join(SWAR, "pipeline"), SWAR):
    if p not in sys.path:
        sys.path.insert(0, p)

from frontend import normalize  # noqa: E402,F401  (re-exported)


def letters(t):
    """Normalized text reduced to Devanagari letters (no spaces, punctuation or danda)."""
    return re.sub(r"[^ऀ-ॿ]|[।॥]", "", normalize(t))


def cer(ref, hyp):
    """Character error rate between two Nepali strings (Levenshtein on letters / reference length)."""
    r, h = letters(ref), letters(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)] / max(1, len(r))


def kriti():
    """Kriti Nepali CTC ASR. .read([wav, ...]) -> [text, ...]; .read_conf(...) -> [(text, confidence), ...]"""
    from kriti_onnx import KritiONNX
    if not os.path.isfile(os.path.join(KRITI_DIR, "kriti_ctc.onnx")):
        sys.exit(f"Kriti ASR model not found in {KRITI_DIR}. Run setup/install_tools.sh or set KRITI_ONNX=...")
    return KritiONNX(KRITI_DIR)


def script_lines():
    """{1: 'sentence', 2: ...} from the numbered lines ("NN. text") of recordings/RECORDING_SCRIPT.md."""
    txt = open(os.path.join(PROJ, "recordings", "RECORDING_SCRIPT.md"), encoding="utf-8").read()
    return {int(n): t.strip() for n, t in re.findall(r"^(\d{2,3})\.\s+(.+)$", txt, flags=re.M)}


def real_voice_clips():
    """Your cleaned real recordings (the 'ground truth' voice for similarity scores)."""
    return sorted(glob.glob(os.path.join(CLEAN, "part_a", "*.wav"))) + \
        sorted(glob.glob(os.path.join(CLEAN, "free_talk", "*.wav")))


class SpeakerSim:
    """ECAPA (speechbrain, VoxCeleb) speaker embeddings. sim(path) = cosine to the centroid of your real clips.
    Your own clips score ~0.83 against that centroid, so treat ~0.8 as 'as close as it gets'."""

    def __init__(self, device=None):
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
        self.torch = torch
        self.dev = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb",
                                                  savedir=os.path.expanduser("~/.cache/ecapa"),
                                                  run_opts={"device": self.dev})
        self.centroid = None
        self.self_sim = None

    def emb(self, path):
        import librosa
        import numpy as np
        x = librosa.load(path, sr=16000)[0]
        with self.torch.no_grad():
            e = self.enc.encode_batch(self.torch.tensor(x).unsqueeze(0).to(self.dev)).squeeze()
        return np.asarray(self.torch.nn.functional.normalize(e, dim=-1).cpu())

    def fit(self, paths=None):
        import numpy as np
        paths = paths or real_voice_clips()
        if not paths:
            sys.exit("No real-voice clips in data/clean/part_a or data/clean/free_talk. Run scripts/data/prep_data.py first.")
        embs = np.stack([self.emb(p) for p in paths])
        c = embs.mean(0)
        self.centroid = c / np.linalg.norm(c)
        self.self_sim = float(np.median(embs @ self.centroid))
        return self

    def sim(self, path):
        if self.centroid is None:
            self.fit()
        return float(self.emb(path) @ self.centroid)


def best_take(takes, slack=0.03):
    """takes: [{'cer':..,'sim':..}, ...] -> lowest CER (within `slack`), then the most similar voice."""
    floor = min(t["cer"] for t in takes)
    return max([t for t in takes if t["cer"] <= floor + slack], key=lambda t: t["sim"])
