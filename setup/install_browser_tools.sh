#!/usr/bin/env bash
# OPTIONAL, only for AI-assistant automation: lets a local agent drive YOUR already-open Colab tab in Brave/Chrome
# over the DevTools protocol (scripts/browser/). You never need this to follow the tutorial by hand.
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv .venv-tools -p 3.11
uv pip install -p .venv-tools playwright==1.66.1
