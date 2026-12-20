#!/usr/bin/env bash
# Data-prep + evaluation environment (.venv): Kriti Nepali ASR (read-back check), ECAPA speaker similarity, librosa,
# Swar/F5-TTS (only for the optional Swar zero-shot comparison). Needs: uv, git, ffmpeg. Disk: ~6 GB + 0.5 GB Kriti.
#   bash setup/install_tools.sh               # GPU (CUDA 12.6 wheels)
#   CUDA=cpu bash setup/install_tools.sh      # CPU only (everything here also runs on CPU, just slower)
#   WITH_SWAR=1 bash setup/install_tools.sh   # also download the Swar TTS weights (1.3 GB) for scripts/swar_say.py
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA="${CUDA:-cu126}"
for c in uv git ffmpeg; do
  command -v "$c" >/dev/null || { echo "missing: $c"; exit 1; }
done

uv venv .venv -p 3.11
uv pip install -p .venv torch==2.7.1 torchaudio==2.7.1 --index-url "https://download.pytorch.org/whl/${CUDA}"
uv pip install -p .venv f5-tts==1.1.22 "numpy<2" "pyarrow<20" speechbrain==1.1.2 librosa soundfile onnxruntime nbformat

[ -d third_party/swar ] || [ -d ../_thirdparty/swar ] || git clone --depth 1 https://github.com/Naamche-Labs/swar third_party/swar

# Kriti Nepali ASR as ONNX (from the Swar release on Hugging Face, ~470 MB)
.venv/bin/hf download Aarjan/swar --include "kriti_onnx/*" --local-dir models/swar >/dev/null
if [ "${WITH_SWAR:-0}" = "1" ]; then
  .venv/bin/hf download Aarjan/swar podvoices_ema.pt vocab.txt --local-dir models/swar >/dev/null
fi
.venv/bin/python -c "import sys; sys.path.insert(0, 'scripts'); import common; common.kriti(); print('OK  Kriti ASR + Swar normalizer')"
