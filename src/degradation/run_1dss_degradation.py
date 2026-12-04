import os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.signal import resample_poly
from ..common import data
from ..common.evaluate import beat_scores, write_rows
from .degrade import CONDITIONS

N = int(os.environ.get("N_TRACKS", 58))


# madmom's RNN beat activation (beat probability every 10 ms), computed exactly as in run_madmom_degradation.py
def beat_activation(rnn, y):
    from madmom.audio.signal import Signal
    y2 = resample_poly(y, 2, 1).astype(np.float32)
    return rnn(Signal(y2, sample_rate=2 * data.SR, num_channels=1))


# the 1D state space expects 50 frames per second and two columns (beat, downbeat): keep the larger of each pair of
# 10 ms frames, and leave the downbeat column at 0 because we only score beats
def to_50fps(act):
    n = len(act) // 2
    beat = np.maximum(act[0:2 * n:2], act[1:2 * n:2])
    return np.stack([keep_peaks(beat), np.zeros(n)], axis=1)


# keep only the top frame of each activation peak (the decoder corrects itself on every frame above 0.4,
# so a peak several frames wide counts as several beats; tested on synthetic activations)
def keep_peaks(beat):
    before = np.concatenate([[0], beat[:-1]])
    after = np.concatenate([beat[1:], [0]])
    is_peak = (beat >= before) & (beat > after)
    return np.where(is_peak, beat, 0.0)


# decode beat times with the 1D state space (Heydari et al. 2022); a new decoder per clip because it keeps state
def decode_1dss(act50):
    from jump_reward_inference.inference import inference_1D
    out = inference_1D(beats_per_bar=[], fps=50).process(act50)
    return out[:, 0]


# one clip in every degradation condition: madmom activation, then 1D state space decoding, then scores
def run_track(t):
    from madmom.features.beats import RNNBeatProcessor
    rnn = RNNBeatProcessor()
    ref, _ = data.load_beats(t)
    x = data.load_audio(data.audio_path(t))
    rows = []
    for cond, fn in CONDITIONS.items():
        est = decode_1dss(to_50fps(beat_activation(rnn, fn(x))))
        for k, v in beat_scores(ref, est).items():
            rows.append(dict(track=t, dataset="gtzan", genre=data.genre(t), method="ss1d", condition=cond, metric=k, value=v))
    print(t, flush=True)
    return rows


# same clips and conditions as run_degradation.py and run_madmom_degradation.py
def main():
    tracks = data.split("test")[::max(1, len(data.split("test")) // N)][:N]
    with ProcessPoolExecutor(int(os.environ.get("WORKERS", 4))) as ex:
        rows = [r for rs in ex.map(run_track, tracks) for r in rs]
    print(write_rows("degradation_1dss.csv", rows))


if __name__ == "__main__":
    main()
