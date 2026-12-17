import sys
import os
import numpy as np
import librosa

MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
NOTES = ['C','C#','D','D#','E','F','F#','G','G#','A','A#','B']

def load_audio(path):
    if not os.path.isfile(path):
        print(f"File not found: {path}")
        sys.exit(1)
    y, sr = librosa.load(path)
    title = os.path.splitext(os.path.basename(path))[0]
    return y, sr, title

def detect_key(y, sr):
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    scores = []
    for i in range(12):
        scores.append((np.corrcoef(chroma, np.roll(MAJOR, i))[0, 1], NOTES[i] + " major"))
        scores.append((np.corrcoef(chroma, np.roll(MINOR, i))[0, 1], NOTES[i] + " minor"))
    scores.sort(reverse=True)
    return scores[:3]

def detect_bpm(y, sr):
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    return float(np.atleast_1d(tempo)[0])

def scale_notes(key_name):
    root, mode = key_name.split()
    steps = [0,2,4,5,7,9,11] if mode == "major" else [0,2,3,5,7,8,10]
    start = NOTES.index(root)
    return [NOTES[(start + s) % 12] for s in steps]

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python keyfinder.py <audio-file>")
        sys.exit(1)

    y, sr, title = load_audio(sys.argv[1])
    top = detect_key(y, sr)
    bpm = detect_bpm(y, sr)

    print(f"\n{title}")
    print(f"Key: {top[0][1]}  (score {top[0][0]:.2f})")
    print("Scale:", " ".join(scale_notes(top[0][1])))
    print(f"BPM: {bpm:.0f}  (could also be {bpm/2:.0f} or {bpm*2:.0f})")
    print("Runner-ups:", ", ".join(f"{name} ({s:.2f})" for s, name in top[1:]))
