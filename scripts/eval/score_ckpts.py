"""Score the fine-tune samples that came back from Colab/Kaggle and build a listening page.

For every samples/<model>/<ref>_<n>.wav: Kriti read-back CER (pronunciation) + ECAPA similarity to the
user's real-voice centroid (sounds-like-you). Prints a per-model table and writes:
  <results>/report.tsv
  <results>/listen.html          one row per test sentence, one player per model (same ref)
Usage: .venv/bin/python scripts/eval/score_ckpts.py colab/results/out
"""
import csv
import html
import os
import sys

import librosa
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import SpeakerSim, cer, kriti  # noqa: E402

TESTS = [
    "नमस्ते साथीहरू, आजको भिडियोमा म तपाईंहरूलाई एउटा नयाँ कुरा सिकाउँदैछु।",
    "नेपालमा धेरै सुन्दर ठाउँहरू छन्, जस्तै पोखरा, लुम्बिनी र सगरमाथा।",
    "यदि तपाईंलाई यो भिडियो मन पर्‍यो भने लाइक र सब्सक्राइब गर्न नबिर्सनुहोस्।",
    "मैले हिजो बजारबाट तीन किलो आलु र दुई किलो प्याज किनेँ।",
    "प्रविधिले हाम्रो जीवनलाई सजिलो बनाएको छ, तर यसको सही प्रयोग गर्नु जरुरी छ।",
    "आज म तपाईंहरूलाई एउटा रमाइलो कथा सुनाउँछु, ध्यान दिएर सुन्नुहोला।",
]


def model_key(m):
    return -1 if m == "base" else int(m.split("-")[-1])


def main():
    out = os.path.abspath(sys.argv[1])
    sdir = os.path.join(out, "samples")
    models = sorted(os.listdir(sdir), key=model_key)
    rows = []
    for m in models:
        for f in sorted(os.listdir(os.path.join(sdir, m))):
            if f.endswith(".wav"):
                ref, n = f[:-4].rsplit("_", 1)
                rows.append({"model": m, "ref": ref, "n": int(n), "file": f"samples/{m}/{f}", "text": TESTS[int(n) - 1]})

    spk = SpeakerSim().fit()
    print(f"your real clips vs your own centroid (ceiling): {spk.self_sim:.3f}")

    heard = kriti().read([os.path.join(out, r["file"]) for r in rows])
    for r, h in zip(rows, heard):
        r["heard"] = h
        r["cer"] = round(cer(r["text"], h), 3)
        r["sim"] = round(spk.sim(os.path.join(out, r["file"])), 3)
        r["dur"] = round(librosa.get_duration(path=os.path.join(out, r["file"])), 2)

    with open(os.path.join(out, "report.tsv"), "w", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)

    refs = sorted({r["ref"] for r in rows})
    print(f"\n{'model':16}" + "".join(f"{r + ' CER%':>12}{r + ' sim':>10}" for r in refs))
    for m in models:
        line = f"{m:16}"
        for ref in refs:
            rr = [r for r in rows if r["model"] == m and r["ref"] == ref]
            line += f"{100 * np.mean([r['cer'] for r in rr]):12.1f}{np.mean([r['sim'] for r in rr]):10.3f}"
        print(line)

    # listening page
    h = ["<meta charset=utf-8><title>Which one sounds like you?</title>",
         "<style>body{font-family:sans-serif;margin:20px}td{padding:6px;border-bottom:1px solid #ddd;vertical-align:top}"
         "th{text-align:left}audio{width:220px}small{color:#666}</style>",
         "<h2>Fine-tuned voice: listen and pick the checkpoint that sounds most like you</h2>",
         "<p>base = original model (no training). checkpoint-N = after N training steps. "
         "Numbers: CER = pronunciation errors (lower better), sim = voice match to your real recordings (higher better).</p>"]
    for ref in refs:
        h.append(f"<h3>Reference style: {ref}</h3><table><tr><th>sentence</th>" + "".join(f"<th>{m}</th>" for m in models) + "</tr>")
        for n in range(1, len(TESTS) + 1):
            h.append(f"<tr><td style='max-width:280px'>{n}. {html.escape(TESTS[n - 1])}</td>")
            for m in models:
                r = next((r for r in rows if r["model"] == m and r["ref"] == ref and r["n"] == n), None)
                h.append("<td></td>" if r is None else
                         f"<td><audio controls preload=none src='{r['file']}'></audio><br>"
                         f"<small>CER {100 * r['cer']:.0f}% · sim {r['sim']:.2f}</small></td>")
            h.append("</tr>")
        h.append("</table>")
    with open(os.path.join(out, "listen.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(h))
    print(f"\nlistening page: {os.path.join(out, 'listen.html')}")


if __name__ == "__main__":
    main()
