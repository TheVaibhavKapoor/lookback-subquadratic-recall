"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("To recall a fact from earlier in a prompt, attention compares every new token with every old one. Its compute grows with the square of the length, and its memory grows with every token.",
         "To recall a fact from earlier in a prompt, attention compares every new token with every old one. Its compute grows with the square of the length, and its memory with every token."),
        ("Cheaper models keep a fixed-size memory instead. The catch: they are worse at recall.",
         "Cheaper models keep a fixed-size memory instead. The catch: they are worse at recall."),
    ]),
    ("context", [
        ("The standard test is associative recall. The model reads pairs of keys and values, then is asked for keys again, and must answer with the right value.",
         "The standard test is associative recall. The model reads key-value pairs, then is asked for keys again, and must answer with the right value."),
        ("Earlier work found that this one skill explains most of the gap between attention and its cheaper rivals. And a model called Based mixed a small window with linear attention to narrow it.",
         "Earlier work found that this one skill explains most of the gap between attention and its cheaper rivals. Based mixed a small window with linear attention to narrow it."),
    ]),
    ("solution", [
        ("Our question: with the same memory budget, should you spend it on a sliding window of exact memories, on one global compressed state, or on both?",
         "Our question: with the same memory budget, should you spend it on a sliding window of exact memories, on one global compressed state, or on both?"),
        ("We call it Lookback. Two-layer models, small enough for a laptop, and every hypothesis written down before training.",
         "We call it Lookback. Two-layer models, small enough for a laptop, and every hypothesis written down before training."),
    ]),
    ("results", [
        ("Our first study failed its own control. Even full attention stayed at chance. So we did not trust the hybrid's small win.",
         "Our first study failed its own control. Even full attention stayed at chance. So we did not trust the hybrid's small win."),
        ("The reason: this task trains on a long plateau, then drops suddenly. Our budget ended on the plateau. So we pre-registered a second study, with six times the training.",
         "The reason: this task trains on a long plateau, then drops suddenly. Our budget ended on the plateau. So we pre-registered a second study, with 6× the training."),
        ("This time, attention escaped the plateau and reached one hundred percent. Every fixed-memory model stayed near chance.",
         "This time, attention escaped the plateau and reached 100%. Every fixed-memory model stayed near chance."),
        ("And the hybrid did not beat either pure form. It lost to the window by four points, and tied linear attention.",
         "And the hybrid did not beat either pure form. It lost to the window by 4 points, and tied linear attention."),
    ]),
    ("outro", [
        ("At small training budgets, recall benchmarks measure how fast a model learns, not how much it can remember. So report the learning curves.",
         "At small training budgets, recall benchmarks measure how fast a model learns, not how much it can remember. So report the learning curves."),
        ("Lookback. Paper, code, and a Colab notebook. Open source.",
         "Lookback. Paper, code, and a Colab notebook. Open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()
