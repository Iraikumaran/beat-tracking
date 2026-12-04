import numpy as np
from ..common.features import FPS


# how regular the onset envelope is: autocorrelation at the beat period divided by the value at lag 0 (0 = no repetition, 1 = perfectly regular)
def regularity(env, bpm):
    x = env - env.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:n]
    lag = int(round(60 * FPS / bpm))
    peak = ac[lag - 2:lag + 3].max()
    return peak / ac[0]


# split the training clips into 3 equal groups by regularity and return the 2 regularity values that separate them
def group_edges(regs):
    return np.percentile(regs, [100 / 3, 200 / 3])


# which group (0 = least regular, 2 = most regular) a regularity value falls into
def group_of(reg, edges):
    return int(np.searchsorted(edges, reg))


# for each group, the tightness that gave the highest mean F on the training clips
def fit_mapping(regs, scores, tightness_values, edges):
    mapping = {}
    for g in range(3):
        rows = [i for i, r in enumerate(regs) if group_of(r, edges) == g]
        means = [np.mean([scores[i][a] for i in rows]) for a in tightness_values]
        mapping[g] = tightness_values[int(np.argmax(means))]
    return mapping


# the tightness to use for a new clip, read from the mapping
def choose_tightness(env, bpm, edges, mapping):
    return mapping[group_of(regularity(env, bpm), edges)]
