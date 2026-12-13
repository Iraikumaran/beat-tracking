import os
import numpy as np
import mir_eval
import torch
from madmom.features.downbeats import DBNDownBeatTrackingProcessor
from ..common import data
from ..common.features import FPS
from ..common.evaluate import write_rows
from ..tcn.run_madmom import tracks
from ..tcn.tcn import train, training_tracks, activation


# turn the two outputs into downbeat times with madmom's decoder for bars of 3 or 4 beats
def decode_downbeats(dbn, act):
    beat, down = act
    # the decoder wants "beat but not downbeat" and "downbeat" as two separate columns
    out = dbn(np.stack([np.maximum(beat - down, 1e-8), down], axis=1))
    return out[out[:, 1] == 1, 0]


# train the two-output network on the same clips, then score its downbeats on the test split
def main():
    model = train(training_tracks(), n_out=2, steps=int(os.environ.get("TCN_STEPS", 3000)))
    torch.save(model.state_dict(), os.path.join(data.RESULTS, "tcn_downbeat.pt"))
    dbn = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=FPS)
    rows = []
    for t in tracks():
        beats, pos = data.load_beats(t)
        if pos is None or pos.max() < 2:
            continue
        est = decode_downbeats(dbn, activation(model, data.load_audio(data.audio_path(t))))
        f = mir_eval.beat.f_measure(beats[pos == 1], est)
        rows.append(dict(track=t, dataset="gtzan", genre=data.genre(t), method="tcn_downbeat", condition="audio", metric="F", value=f))
    print(write_rows("downbeat_tcn.csv", rows))
    print("tcn_downbeat mean F", round(float(np.mean([r["value"] for r in rows])), 3), "over", len(rows), "clips")


if __name__ == "__main__":
    main()
