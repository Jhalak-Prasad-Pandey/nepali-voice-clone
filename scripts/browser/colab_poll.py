"""Ask the cdp_server for Colab status: robot-check dialog, upload progress, and log lines from cell outputs."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SNIPPET = r'''
import re
alerts = []
# only real pop-up dialogs count (the release-notes panel mentions some of these phrases too)
for d in pg.locator("[role=dialog], [role=alertdialog], mwc-dialog, md-dialog, paper-dialog").all():
    try:
        if d.is_visible(timeout=500):
            t = d.inner_text(timeout=2000).strip().replace("\n", " ")
            if t:
                alerts.append(t[:160])
    except Exception:
        pass
lines = []
try:
    lines += pg.locator(".cell.code").last.inner_text(timeout=5000).splitlines()   # the running (last) cell
except Exception:
    pass
for fr in pg.frames:
    if "outputframe" in fr.url:
        try:
            lines += fr.inner_text("body", timeout=3000).splitlines()
        except Exception:
            pass
for a in alerts:
    print("ALERT:", a)
pat = re.compile(r"^\[ *[0-9.]+ min\]|Traceback|Error:|OutOfMemoryError|Eval Loss|trainable params|Saved checkpoint|^Step [0-9]+0 \||ALL DONE|nepali_voice_results.zip\b(?!.*16:09)")
lines = [x for l in lines for x in re.sub(r"(Training:[^\]]*\])", r"\n", l).splitlines()]
for l in lines:
    l = l.strip()
    if pat.search(l):
        print(l[:300])
'''
r = subprocess.run([sys.executable, os.path.join(HERE, "send.py")], input=SNIPPET, text=True, capture_output=True,
                   env={**os.environ, "CDP_TIMEOUT": "60"})
print(r.stdout.strip() or r.stderr.strip()[-300:])
