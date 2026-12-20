#!/usr/bin/env bash
# Inference environment for scripts/speak.py: OmniVoice (+ LoRA support) in .venv-omni, plus Swar's Nepali text
# normalizer (numbers -> words). Needs: uv, git, ffmpeg. Disk: ~6 GB (CUDA PyTorch) + 0.8 GB model download.
#   bash setup/install_omnivoice.sh            # NVIDIA GPU (CUDA 12.8 wheels; driver >= 570)
#   CUDA=cpu bash setup/install_omnivoice.sh   # no NVIDIA GPU: CPU-only PyTorch (works, ~18x slower than real time)
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA="${CUDA:-cu128}"
for c in uv git ffmpeg; do
  command -v "$c" >/dev/null || { echo "missing: $c  (uv: curl -LsSf https://astral.sh/uv/install.sh | sh ; ffmpeg/git: your package manager)"; exit 1; }
done

uv venv .venv-omni -p 3.11
uv pip install -p .venv-omni torch==2.8.0 torchaudio==2.8.0 --index-url "https://download.pytorch.org/whl/${CUDA}"
uv pip install -p .venv-omni "omnivoice[lora] @ git+https://github.com/k2-fsa/OmniVoice.git@e3c7218" soundfile librosa

# Swar (MIT): we only use its Nepali text normalizer (frontend/) here, and its Kriti ASR loader in the tools env
[ -d third_party/swar ] || [ -d ../_thirdparty/swar ] || git clone --depth 1 https://github.com/Naamche-Labs/swar third_party/swar

# download the OmniVoice weights now (~0.8 GB) so the first speak.py run is quick
.venv-omni/bin/hf download k2-fsa/OmniVoice >/dev/null
.venv-omni/bin/python -c "import torch, omnivoice; print('OK  torch', torch.__version__, '| CUDA GPU:', torch.cuda.is_available())"
echo "Next: put a voice in voices/<name>/ (see voices/README.md), then:"
echo "  .venv-omni/bin/python scripts/speak.py \"नमस्ते साथीहरू!\" --voice <name>"
