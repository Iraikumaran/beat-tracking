import os
from ..common import data
from ..common.features import onset_envelope
from ..common.evaluate import beat_scores, write_rows
from ..tempo_change.stretch import ramp, ramp_times
from .ellis import ellis_tempo, track_beats
from .follow import local_periods, track_beats_follow

N = int(os.environ.get("N_TRACKS", 60))


# fixed-period DP and tempo-following DP on one clip, scored against the given true beats
def score_both(track, y, ref, condition):
    env = onset_envelope(y)
    bpm = ellis_tempo(env)
    est = {"dp_fixed": track_beats(env, bpm, 100),
           "dp_follow": track_beats_follow(env, local_periods(env, bpm), 100)}
    rows = []
    for method, beats in est.items():
        for k, v in beat_scores(ref, beats).items():
            rows.append(dict(track=track, dataset="gtzan", genre=data.genre(track), method=method, condition=condition, metric=k, value=v))
    return rows


# every clip twice: as it is, and with the tempo ramped from 0.85x to 1.15x speed
def main():
    rows = []
    tracks = data.split("test")[::max(1, len(data.split("test")) // N)][:N]
    for t in tracks:
        x = data.load_audio(data.audio_path(t))
        ref, _ = data.load_beats(t)
        rows += score_both(t, x, ref, "clean")
        y, centres, factors = ramp(x, 0.85, 1.15)
        rows += score_both(t, y, ramp_times(ref, centres, factors), "ramp_0.85_1.15")
        print(t, flush=True)
    print(write_rows("dp_follow.csv", rows))


if __name__ == "__main__":
    main()
