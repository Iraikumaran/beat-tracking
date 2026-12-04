from ..common import data
from ..common.features import onset_envelope
from ..common.evaluate import beat_scores, write_rows
from .ellis import ellis_tempo, track_beats
from .auto_tight import regularity, group_edges, fit_mapping, choose_tightness

TIGHTNESS = (10, 30, 100, 300, 1000, 3000)


# onset envelope and estimated tempo of one clip
def envelope_and_tempo(track):
    env = onset_envelope(data.load_audio(data.audio_path(track)))
    return env, ellis_tempo(env)


# True if the wav file starts like a normal wav (GTZAN has one broken file, jazz.00054, in the train split)
def readable(track):
    with open(data.audio_path(track), "rb") as f:
        return f.read(4) == b"RIFF"


# tightness sweep on the training clips: regularity of each clip and its F for every tightness
def train_sweep():
    regs, scores = [], []
    for t in data.split("train"):
        if not readable(t):
            continue
        ref, _ = data.load_beats(t)
        env, bpm = envelope_and_tempo(t)
        regs.append(regularity(env, bpm))
        scores.append({a: beat_scores(ref, track_beats(env, bpm, a))["F"] for a in TIGHTNESS})
    return regs, scores


# one result row per metric in the shared format
def rows_for(track, method, scores):
    return [dict(track=track, dataset="gtzan", genre=data.genre(track), method=method, condition="est_tempo", metric=k, value=v)
            for k, v in scores.items()]


# fit the regularity -> tightness mapping on train, then compare it with fixed tightness 100 on test
def main():
    regs, scores = train_sweep()
    edges = group_edges(regs)
    mapping = fit_mapping(regs, scores, TIGHTNESS, edges)
    print("regularity edges", edges, "tightness per group", mapping, flush=True)
    rows = []
    for t in data.split("test"):
        ref, _ = data.load_beats(t)
        env, bpm = envelope_and_tempo(t)
        alpha = choose_tightness(env, bpm, edges, mapping)
        rows += rows_for(t, "dp_autotight", beat_scores(ref, track_beats(env, bpm, alpha)))
        rows += rows_for(t, "dp_tight100", beat_scores(ref, track_beats(env, bpm, 100)))
        print(t, alpha, flush=True)
    print(write_rows("dp_autotight.csv", rows))


if __name__ == "__main__":
    main()
