import os
import subprocess
import tempfile
import numpy as np
from scipy.io import wavfile
from ..common.data import SR


def ffmpeg_filter(x, filt, codec_args=()):
    # write a temporary wav, run one ffmpeg audio filter on it and read the result back
    with tempfile.TemporaryDirectory() as d:
        src, dst = os.path.join(d, "in.wav"), os.path.join(d, "out.wav")
        wavfile.write(src, SR, (np.clip(x, -1, 1) * 32767).astype(np.int16))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", src, "-af", filt, "-ar", str(SR), "-ac", "1", dst], check=True)
        return wavfile.read(dst)[1].astype(np.float32) / 32768.0


def stretch(x, factor):
    # change the speed by factor without changing the pitch (ffmpeg atempo filter)
    return ffmpeg_filter(x, f"atempo={factor}")


FADE = int(0.01 * SR)


def join(parts):
    # glue audio pieces together with a 10 ms crossfade so the joins do not click
    out = parts[0]
    w = np.linspace(0, 1, FADE)
    for p in parts[1:]:
        out = np.concatenate([out[:-FADE], out[-FADE:] * (1 - w) + p[:FADE] * w, p[FADE:]])
    return out


def splice(x, a, b, cut_time):
    # one sudden change: the part before cut_time is stretched by a, the rest by b
    i = int(cut_time * SR)
    first, second = stretch(x[:i], a), stretch(x[i:], b)
    return join([first, second]), len(first) / SR


def ramp(x, f_start, f_end, chunk_s=1.0):
    # a gradual change: 1 s pieces of the source are stretched by factors on a straight line
    n = int(chunk_s * SR)
    chunks = [x[i:i + n] for i in range(0, len(x) - n + 1, n)]
    targets = np.linspace(f_start, f_end, len(chunks))
    parts = [stretch(c, f) for c, f in zip(chunks, targets)]
    # ffmpeg is not exact on short pieces, so use the factor each piece really got
    lengths = np.array([len(p) for p in parts])
    factors = n / lengths
    # where each piece sits in the output (every join overlaps by one fade)
    starts = np.concatenate([[0], np.cumsum(lengths[:-1] - FADE)])
    centres = (starts + lengths / 2) / SR
    return join(parts), centres, factors


def ramp_times(times, centres, factors, chunk_s=1.0):
    # where times of the source clip (e.g. annotated beats) end up in the ramped clip
    lengths = chunk_s / factors
    starts = centres - lengths / 2
    times = np.asarray(times)
    times = times[times < len(factors) * chunk_s]
    k = (times // chunk_s).astype(int)
    return starts[k] + (times - k * chunk_s) / factors[k]
