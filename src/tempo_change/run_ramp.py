import os
import numpy as np
from ..common import data
from ..common.features import onset_envelope
from ..common.evaluate import write_rows
from .stretch import ramp
from .local_tempo import local_tempo
from .detect import detect_change

N = int(os.environ.get("N_TRACKS", 60))
RAMPS = ((0.85, 1.15), (1.15, 0.85))
WINDOWS = (4.0, 6.0, 8.0)


def errors(bpms, truth):
    # relative error, and the same error after forgiving octave jumps (x2 or /2)
    r = np.log2(bpms / truth)
    folded = r - np.round(r)
    return np.median(np.abs(bpms - truth) / truth), np.median(2 ** np.abs(folded) - 1)


def librosa_local(y):
    # librosa's own time-varying tempo, one value per 512-sample frame
    import librosa
    fn = getattr(librosa.feature, "tempo", None) or librosa.beat.tempo
    bpms = fn(y=y, sr=data.SR, aggregate=None)
    return np.arange(len(bpms)) * 512 / data.SR, bpms


def main():
    use_librosa = "librosa" in os.environ.get("METHODS", "librosa")
    rows = []
    tracks = data.split("test")[::max(1, len(data.split("test")) // N)][:N]
    for t in tracks:
        x = data.load_audio(data.audio_path(t))
        ref = data.ref_tempo(data.load_beats(t)[0])
        for a, b in RAMPS:
            y, centres, factors = ramp(x, a, b)
            env = onset_envelope(y)
            base = dict(track=t, dataset="gtzan", genre=data.genre(t), condition=f"ramp_{a}_{b}")
            runs = {f"local_{int(w)}s": local_tempo(env, w) for w in WINDOWS}
            if use_librosa:
                runs["librosa_local"] = librosa_local(y)
            for method, (times, bpms) in runs.items():
                truth = ref * np.interp(times, centres, factors)
                rel, rel_folded = errors(bpms, truth)
                rows += [dict(base, method=method, metric="rel_err", value=rel),
                         dict(base, method=method, metric="rel_err_folded", value=rel_folded)]
            # on a straight ramp the best single split point is the middle of the clip
            times, bpms = runs["local_6s"]
            err = abs(detect_change(times, bpms) - centres[len(centres) // 2])
            rows.append(dict(base, method="change_folded", metric="abs_err_mid_s", value=err))
        print(t, flush=True)
    print(write_rows("tempo_ramp.csv", rows))


if __name__ == "__main__":
    main()
