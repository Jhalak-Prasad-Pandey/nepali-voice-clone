"""Turn messy draft narrations into clean (clip, exact transcript) pairs using the canonical story scripts.

1. Cut each draft at every pause into phrases; Kriti transcribes each phrase.
2. Find each phrase's place in its story script (fuzzy semi-global alignment on a spelling-tolerant skeleton,
   with a small preference for continuing where the previous phrase ended).
3. Choose spoken variants {a|b} in the script that best match what was heard.
4. Drop restarts: a phrase whose script words are spoken again by a later valid phrase is an abandoned take.
   Drop phrases with internal repetition or a poor match.
5. Merge consecutive phrases that continue the script into 1.2-12 s clips; text = corrected script words.
6. Read every clip back with Kriti and flag/drop clips that still don't match.

Usage: .venv/bin/python scripts/data/align_drafts.py
Output: data/clean/more_clips/*.wav, data/clean/more_clips.tsv, data/clean/more_phrases.tsv (debug)
"""
import csv
import itertools
import os
import re
import sys

import librosa
import numpy as np
import soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prep_data import PROJ, SR, cer, kriti, level, load  # noqa: E402
from prep_more import SRC, drafts  # noqa: E402

SCRIPTS = os.path.join(PROJ, "data", "scripts")
OUT = os.path.join(PROJ, "data", "clean", "more_clips")
MAX_CLIP, MIN_CLIP = 12.0, 1.2
PAD = 0.12

# ---------- script parsing ----------


def parse_script(path):
    body = " ".join(l.strip() for l in open(path, encoding="utf-8") if l.strip() and not l.startswith("#"))
    toks = []
    for m in re.finditer(r"\{([^}]*)\}([^\s{]*)|(\S+)", body):
        if m.group(3) is not None:
            toks.append([m.group(3)])
        else:
            toks.append([alt + m.group(2) for alt in m.group(1).split("|")])
    return toks


_MAP = str.maketrans({"ी": "ि", "ू": "ु", "ई": "इ", "ऊ": "उ", "ढ": "ड", "ष": "स", "श": "स", "व": "ब", "ण": "न",
                      "ञ": "न", "ङ": "न", "ृ": "र", "ऋ": "र", "य": "य"})
_DROP = re.compile(r"[^ऀ-ॿ]|[्ँंः़।॥‌‍]")


def skel(text):
    return _DROP.sub("", text.translate(_MAP))


def skel_tokens(toks, alt_idx=None):
    """skeleton of alt-0 (or chosen) text + per-char token index"""
    s, owner = [], []
    for k, t in enumerate(toks):
        w = skel(t[0] if alt_idx is None else t[alt_idx[k]])
        s.append(w)
        owner += [k] * len(w)
    return "".join(s), np.array(owner)

# ---------- alignment ----------


def _row_dp(h, W, free_start):
    """Edit-distance DP rows, vectorised over W. Returns last row (len(W)+1)."""
    n = len(W)
    Warr = np.frombuffer(W.encode("utf-32-le"), dtype=np.uint32) if n else np.zeros(0, np.uint32)
    prev = np.zeros(n + 1) if free_start else np.arange(n + 1, dtype=float)
    ar = np.arange(n + 1, dtype=float)
    for i, ch in enumerate(h, 1):
        cost = (Warr != ord(ch)).astype(float)
        cand = np.empty(n + 1)
        cand[0] = i
        cand[1:] = np.minimum(prev[:-1] + cost, prev[1:] + 1)
        prev = np.minimum.accumulate(cand - ar) + ar     # horizontal moves (+1 each)
    return prev


def locate(h, S, expect, lam=0.004):
    """best substring S[a:b] for hyp skeleton h; mild penalty for distance from the expected position."""
    if not h:
        return 0, 0, 1e9
    last = _row_dp(h, S, True)
    pen = last + lam * np.abs(np.arange(len(S) + 1) - (expect + len(h)))
    b = int(np.argmin(pen))
    dist = float(last[b])
    # reversed pass anchored at b (alignment must end exactly at b), free end -> best start
    rlast = _row_dp(h[::-1], S[:b][::-1], False)
    a = b - int(np.argmin(rlast))
    return a, b, dist


def edit(a, b):
    return float(_row_dp(a, b, False)[-1]) if a else float(len(b))

# ---------- main ----------


def phrases(w, top_db=35, bridge=0.18, min_len=0.35):
    isl = []
    for a, b in librosa.effects.split(w, top_db=top_db, frame_length=2048, hop_length=256):
        if isl and (a - isl[-1][1]) / SR < bridge:
            isl[-1][1] = int(b)
        else:
            isl.append([int(a), int(b)])
    return [(a, b) for a, b in isl if (b - a) / SR >= min_len]


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    k = kriti()
    tmp = os.path.join(PROJ, "data", "clean", "_phr_tmp")
    os.makedirs(tmp, exist_ok=True)
    all_phr, clips = [], []
    for name, slug, story in drafts():
        toks = parse_script(os.path.join(SCRIPTS, story + ".txt"))
        S, owner = skel_tokens(toks)
        w = load(os.path.join(SRC, name))
        segs = phrases(w)
        paths = []
        for i, (a, b) in enumerate(segs):
            p = os.path.join(tmp, f"{slug}_{i:03d}.wav")
            sf.write(p, w[max(0, a - int(PAD * SR)):b + int(PAD * SR)], SR)
            paths.append(p)
        hyps = k.read(paths)
        P = []
        ptr = 0
        for i, ((a, b), hyp) in enumerate(zip(segs, hyps)):
            h = skel(hyp)
            sa, sb, dist = locate(h, S, ptr)
            if sb <= sa or not h:
                P.append(dict(slug=slug, i=i, a=a, b=b, hyp=hyp, ok=False, why="empty"))
                continue
            k0, k1 = int(owner[sa]), int(owner[sb - 1])
            # pick spoken variants inside the span
            span = toks[k0:k1 + 1]
            multi = [j for j, t in enumerate(span) if len(t) > 1]
            best = None
            for combo in itertools.islice(itertools.product(*[range(len(span[j])) for j in multi]), 81):
                choice = [0] * len(span)
                for j, c in zip(multi, combo):
                    choice[j] = c
                txt = " ".join(t[c] for t, c in zip(span, choice))
                d = edit(h, skel(txt))
                if best is None or d < best[0]:
                    best = (d, txt)
            d, txt = best
            chosen = txt.split(" ")
            q = d / max(1, len(h))
            ratio = len(h) / max(1, len(skel(txt)))
            ok = q <= 0.30 and 0.75 <= ratio <= 1.15
            P.append(dict(slug=slug, i=i, a=a, b=b, hyp=hyp, k0=k0, k1=k1, text=txt, words=chosen, q=round(q, 3),
                          ratio=round(ratio, 2), ok=ok, why="" if ok else ("match" if q > 0.30 else "repeat/partial")))
            if q <= 0.35:
                ptr = sb
        # restarts: a valid phrase whose tokens are re-spoken by a later valid phrase is an abandoned take
        for i, p in enumerate(P):
            if not p["ok"]:
                continue
            for q_ in P[i + 1:i + 7]:
                if q_["ok"] and q_["k0"] <= p["k1"] and q_["k1"] >= p["k0"]:
                    p["ok"], p["why"] = False, "restart(superseded)"
                    break
        # merge consecutive continuing phrases into clips
        cur = None
        for p in P:
            if not p["ok"]:
                if cur:
                    clips.append(cur)
                cur = None
                continue
            if cur and p["k0"] == cur["k1"] + 1 and (p["b"] - cur["a"]) / SR <= MAX_CLIP:
                cur.update(b=p["b"], k1=p["k1"], text=cur["text"] + " " + p["text"], words=cur["words"] + p["words"])
            else:
                if cur:
                    clips.append(cur)
                cur = dict(slug=slug, story=story, a=p["a"], b=p["b"], k0=p["k0"], k1=p["k1"], text=p["text"],
                           words=list(p["words"]), toks=toks, w=w)
        if cur:
            clips.append(cur)
        all_phr += P
        kept = sum((p["b"] - p["a"]) for p in P if p["ok"]) / SR
        print(f"{slug}: {len(P)} phrases, kept {sum(p['ok'] for p in P)} ({kept:.0f}s)", flush=True)

    # write clips, read back, verify
    rows = []
    n_by = {}
    for c in clips:
        dur = (c["b"] - c["a"]) / SR + 2 * PAD
        if dur < MIN_CLIP:
            continue
        n = n_by.get(c["slug"], 0)
        n_by[c["slug"]] = n + 1
        path = os.path.join(OUT, f"{c['slug']}_{n:03d}.wav")
        seg = c["w"][max(0, c["a"] - int(PAD * SR)):c["b"] + int(PAD * SR)]
        sf.write(path, level(seg), SR, subtype="PCM_16")
        rows.append(dict(file=os.path.relpath(path, PROJ), text=c["text"], dur=round(dur, 2), story=c["story"],
                         slug=c["slug"]))
    heard = k.read([os.path.join(PROJ, r["file"]) for r in rows])
    kept_clips = [c for c in clips if (c["b"] - c["a"]) / SR + 2 * PAD >= MIN_CLIP]
    final = []
    for r, h, c in zip(rows, heard, kept_clips):
        hs = skel(h)
        toks, words, k0, k1 = c["toks"], c["words"], c["k0"], c["k1"]
        best = None
        for ds in (-1, 0, 1):          # -1: add the previous script word, +1: drop the first word
            for de in (-1, 0, 1):      # +1: add the next script word, -1: drop the last word
                ws = list(words)
                if ds == -1 and k0 > 0:
                    ws = [toks[k0 - 1][0]] + ws
                elif ds == 1 and len(ws) > 1:
                    ws = ws[1:]
                if de == 1 and k1 + 1 < len(toks):
                    ws = ws + [toks[k1 + 1][0]]
                elif de == -1 and len(ws) > 1:
                    ws = ws[:-1]
                cand = " ".join(ws)
                d = edit(hs, skel(cand)) + 0.5 * (abs(ds) + abs(de))   # small cost for changing the edges
                if best is None or d < best[0]:
                    best = (d, cand)
        r["text"] = best[1]
        r["asr"], r["cer"] = h, round(cer(r["text"], h), 3)
        r["ratio"] = round(len(hs) / max(1, len(skel(r["text"]))), 2)
        if r["cer"] > 0.20 or r["ratio"] > 1.15:
            os.remove(os.path.join(PROJ, r["file"]))
            print(f"  drop {os.path.basename(r['file'])}: CER {100 * r['cer']:.0f}% ratio {r['ratio']}")
            continue
        final.append(r)
    rows = final
    with open(os.path.join(PROJ, "data", "clean", "more_clips.tsv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["file", "text", "dur", "story", "slug", "cer", "ratio", "asr"], delimiter="\t")
        wr.writeheader()
        wr.writerows(rows)
    with open(os.path.join(PROJ, "data", "clean", "more_phrases.tsv"), "w", newline="", encoding="utf-8") as f:
        keys = ["slug", "i", "a", "b", "ok", "why", "q", "ratio", "hyp", "text"]
        wr = csv.DictWriter(f, fieldnames=keys, delimiter="\t", extrasaction="ignore")
        wr.writeheader()
        wr.writerows(all_phr)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    c = np.array([r["cer"] for r in rows])
    d = np.array([r["dur"] for r in rows])
    print(f"\nclips {len(rows)}  total {d.sum() / 60:.1f} min  median CER {100 * np.median(c):.1f}%  "
          f"CER<=10%: {(c <= 0.10).sum()} ({d[c <= 0.10].sum() / 60:.1f} min)  "
          f"10-20%: {((c > 0.10) & (c <= 0.20)).sum()}  >20%: {(c > 0.20).sum()}")


if __name__ == "__main__":
    main()
