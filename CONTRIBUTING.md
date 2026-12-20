# Contributing

Issues and pull requests are welcome, especially:
- results with **your** voice (which reference style, model and settings worked, measured like in
  `docs/tutorial/06-test-and-compare.md`). Numbers and impressions only: **never attach voice recordings**.
- Nepali words or numbers that come out wrong, with a respelling that works.
- fixes for other platforms (Windows/WSL2, macOS CPU) and newer model versions.

Ground rules:
- **No voice data in the repo**: no recordings, reference clips, generated audio, datasets or trained adapters,
  for anyone's voice. `.gitignore` blocks the usual paths; check `git status` before committing.
- Only clone voices with the owner's consent. Contributions that help impersonate people will be closed.
- Notebooks are generated: edit the scripts (`scripts/speak.py`, `training/*.py`) or `notebooks/build_notebooks.py`,
  then run `python notebooks/build_notebooks.py`. The check workflow fails if they're out of sync.
- `scripts/browser/` is an optional helper that lets an AI assistant drive the author's own Colab tab. It isn't
  needed for the tutorial.
