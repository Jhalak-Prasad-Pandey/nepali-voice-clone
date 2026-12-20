"""Quality report for recordings: duration, speech time, loudness, noise floor, SNR, clipping.

Usage: .venv/bin/python scripts/data/analyze_audio.py FILE [FILE ...]
"""
import sys

import subprocess

import librosa
import numpy as np


def db(x):
    return 20 * np.log10(np.maximum(x, 1e-9))


def report(path):
    sr = 24000
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sr), "-"],
                         capture_output=True, check=True).stdout
    w = np.frombuffer(raw, np.float32)
    frame, hop = 1024, 256
    rms = librosa.feature.rms(y=w, frame_length=frame, hop_length=hop)[0]
    rms_db = db(rms)
    noise = np.percentile(rms_db, 10)          # quietest frames ~ room noise
    speech = np.percentile(rms_db, 95)         # loud frames ~ voice level
    voiced = rms_db > noise + 15
    speech_sec = voiced.sum() * hop / sr
    clip = np.mean(np.abs(w) > 0.99) * 100
    peak = db(np.abs(w).max())
    return dict(file=path.split("/")[-1], dur=len(w) / sr, speech=speech_sec, peak=peak, voice=speech,
                noise=noise, snr=speech - noise, clip=clip)


def main():
    rows = [report(p) for p in sys.argv[1:]]
    print(f"{'file':16} {'dur':>6} {'speech':>6} {'peak':>6} {'voice':>6} {'noise':>6} {'SNR':>5} {'clip%':>6}  flags")
    for r in rows:
        flags = []
        if r["snr"] < 30:
            flags.append("NOISY")
        if r["clip"] > 0.01 or r["peak"] > -0.3:
            flags.append("CLIPPING")
        if r["voice"] < -30:
            flags.append("QUIET")
        print(f"{r['file']:16} {r['dur']:6.2f} {r['speech']:6.2f} {r['peak']:6.1f} {r['voice']:6.1f} "
              f"{r['noise']:6.1f} {r['snr']:5.1f} {r['clip']:6.3f}  {' '.join(flags)}")
    snr = np.array([r["snr"] for r in rows])
    print(f"\nfiles: {len(rows)}  total {sum(r['dur'] for r in rows):.1f}s  speech {sum(r['speech'] for r in rows):.1f}s  "
          f"SNR median {np.median(snr):.1f} dB (min {snr.min():.1f})")


if __name__ == "__main__":
    main()
