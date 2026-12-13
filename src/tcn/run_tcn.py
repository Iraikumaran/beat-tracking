import os
import time
import numpy as np
import torch
from madmom.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor
from ..common import data
from ..common.features import FPS
from ..common.evaluate import beat_scores, write_rows
from ..degradation.run_1dss_degradation import beat_activation, to_50fps, decode_1dss
from .model import pick_beats
from .run_madmom import to_signal, tracks
from .tcn import train, training_tracks, activation, receptive_field


# score one method on one clip and add its rows, including the processing time per minute of audio
def add_rows(rows, t, method, ref, est, seconds, minutes):
    base = dict(track=t, dataset="gtzan", genre=data.genre(t), method=method, condition="clean")
    rows += [dict(base, metric=k, value=v) for k, v in beat_scores(ref, est).items()]
    rows.append(dict(base, metric="sec_per_min", value=seconds / minutes))


# train both networks, then run every beat tracker on every test clip
def main():
    steps = int(os.environ.get("TCN_STEPS", 3000))
    models = {}
    for name, copies in (("tcn", 0), ("tcn_aug", 2)):
        start = time.perf_counter()
        models[name] = train(training_tracks(), copies=copies, steps=steps)
        torch.save(models[name].state_dict(), os.path.join(data.RESULTS, name + "_beat.pt"))
        print(f"{name}: trained in {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    print("receptive field:", receptive_field(), "frames,", round(receptive_field() / FPS, 2), "s")
    print("parameters:", sum(p.numel() for p in models["tcn"].parameters()))
    rnn, mm_dbn = RNNBeatProcessor(), DBNBeatTrackingProcessor(fps=100)
    dbn = DBNBeatTrackingProcessor(fps=FPS)
    rows, mm_times = [], []
    for t in tracks():
        ref, _ = data.load_beats(t)
        x = data.load_audio(data.audio_path(t))
        minutes = len(x) / data.SR / 60
        for name, model in models.items():
            start = time.perf_counter()
            act = activation(model, x)[0]
            net_time = time.perf_counter() - start
            for suffix, decode in (("_peak", pick_beats), ("_dbn", dbn)):
                start = time.perf_counter()
                est = decode(act)
                add_rows(rows, t, name + suffix, ref, est, net_time + time.perf_counter() - start, minutes)
        start = time.perf_counter()
        est = decode_1dss(to_50fps(beat_activation(rnn, x)))
        add_rows(rows, t, "madmom_1dss", ref, est, time.perf_counter() - start, minutes)
        # madmom's own decoder, timed here too so the speed comparison is on one machine (not saved to the CSV)
        start = time.perf_counter()
        mm_dbn(rnn(to_signal(x)))
        mm_times.append((time.perf_counter() - start) / minutes)
        print(t, flush=True)
    print(write_rows("tcn_gtzan.csv", rows))
    for m in dict.fromkeys(r["method"] for r in rows):
        print(m, {k: round(float(np.mean([r["value"] for r in rows if r["method"] == m and r["metric"] == k])), 3)
                  for k in ("F", "CMLt", "AMLt", "sec_per_min")})
    print("madmom_rnn_dbn sec_per_min on this machine:", round(float(np.mean(mm_times)), 3))


if __name__ == "__main__":
    main()
