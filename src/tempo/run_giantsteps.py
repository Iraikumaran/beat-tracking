import os
import time
from ..common import giantsteps as gs
from ..common.features import onset_envelope
from ..common.evaluate import write_rows
from ..tempo_change.run_compare_stretch import librosa_tempo, madmom_tempo
from .metrics import acc1, acc2, octave_label
from .run_tempo import METHODS

# which reference systems to run as well (madmom is slow on 2-minute clips)
EXTRA = os.environ.get("METHODS", "librosa")
N = int(os.environ.get("N_TRACKS", 0))


def tempo_rows(base, est, ref, seconds):
    return [dict(base, metric="bpm", value=est), dict(base, metric="ref_bpm", value=ref),
            dict(base, metric="acc1", value=int(acc1(est, ref))), dict(base, metric="acc2", value=int(acc2(est, ref))),
            dict(base, metric="octave", value=octave_label(est, ref)), dict(base, metric="seconds", value=seconds)]


def main():
    methods = dict(METHODS)
    if "librosa" in EXTRA:
        methods["librosa"] = librosa_tempo
    if "madmom" in EXTRA:
        methods["madmom"] = madmom_tempo
    names = gs.tracks()
    if N:
        names = names[::max(1, len(names) // N)][:N]
    rows = []
    for t in names:
        x = gs.load_audio(gs.audio_path(t))
        env = onset_envelope(x)
        ref = gs.ref_tempo(t)
        for name, fn in methods.items():
            # our methods take the onset envelope, the reference systems take the audio
            start = time.time()
            est = fn(env) if name in METHODS else fn(x)
            base = dict(track=t, dataset="giantsteps", genre=gs.genre(t), method=name, condition="clean")
            rows += tempo_rows(base, est, ref, time.time() - start)
        print(t, flush=True)
    print(write_rows("tempo_giantsteps.csv", rows))


if __name__ == "__main__":
    main()
