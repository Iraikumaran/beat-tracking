import os
import subprocess
import numpy as np
from .data import ROOT, SR

# GiantSteps Tempo: 664 two-minute EDM previews with one tempo label each
GS_DIR = os.environ.get("GIANTSTEPS", os.path.join(ROOT, "data", "giantsteps-tempo-dataset"))


def audio_path(track):
    return os.path.join(GS_DIR, "audio", track + ".mp3")


def tracks():
    # every clip that has both an mp3 and a tempo label
    ann = os.path.join(GS_DIR, "annotations_v2", "tempo")
    if not os.path.isdir(ann):
        raise FileNotFoundError(f"GiantSteps not found in {GS_DIR}: run bash scripts/get_data.sh giantsteps")
    names = sorted(f[:-4] for f in os.listdir(ann) if f.endswith(".bpm"))
    found = [n for n in names if os.path.exists(audio_path(n))]
    if not found:
        raise FileNotFoundError(f"No GiantSteps mp3 files in {GS_DIR}/audio: run bash scripts/get_data.sh giantsteps")
    return found


def ref_tempo(track):
    # v2 labels are the crowd-corrected tempi of Schreiber and Mueller
    with open(os.path.join(GS_DIR, "annotations_v2", "tempo", track + ".bpm")) as f:
        return float(f.read().split()[0])


def genre(track):
    path = os.path.join(GS_DIR, "annotations", "genre", track + ".genre")
    if not os.path.exists(path):
        return "unknown"
    with open(path) as f:
        return f.read().strip() or "unknown"


def load_audio(path):
    # ffmpeg decodes the mp3 straight to mono float samples at our sample rate
    cmd = ["ffmpeg", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()
