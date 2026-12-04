import numpy as np
from ..common.features import FPS


# autocorrelation of a piece of the onset envelope, one value per lag
def autocorr(x):
    x = x - x.mean()
    n = len(x)
    f = np.fft.rfft(x, 2 * n)
    return np.fft.irfft(f * np.conj(f))[:n]


# beat period (in frames) for every frame: estimated in 8 s windows every 1 s, kept within -25%/+33% of the global period so it cannot jump an octave
def local_periods(env, bpm, win_s=8.0, hop_s=1.0):
    p0 = 60 * FPS / bpm
    lo, hi = int(0.75 * p0), int(np.ceil(1.33 * p0))
    win, hop = int(win_s * FPS), int(hop_s * FPS)
    centres, periods = [], []
    for start in range(0, max(1, len(env) - win + 1), hop):
        ac = autocorr(env[start:start + win])
        periods.append(lo + np.argmax(ac[lo:hi + 1]))
        centres.append(start + win / 2)
    return np.interp(np.arange(len(env)), centres, periods)


# Ellis DP where the penalty at frame t uses the local period p(t) instead of one fixed period
def track_beats_follow(env, periods, tightness=100.0):
    n = len(env)
    score = env.astype(float).copy()
    back = -np.ones(n, dtype=int)
    for t in range(n):
        p = periods[t]
        lo, hi = int(round(p / 2)), int(round(2 * p))
        if t - hi < 0:
            continue
        prev_frames = np.arange(t - hi, t - lo + 1)
        penalty = -tightness * np.log((t - prev_frames) / p) ** 2
        cand = score[prev_frames] + penalty
        k = np.argmax(cand)
        score[t] = env[t] + cand[k]
        back[t] = prev_frames[k]
    return backtrace(score, back, periods[-1])


# start at the best-scoring frame in the last beat period and follow the stored links back to the start
def backtrace(score, back, last_period):
    n = len(score)
    tail = np.arange(max(0, n - int(last_period)), n)
    t = tail[np.argmax(score[tail])]
    beats = []
    while t >= 0:
        beats.append(t)
        t = back[t]
    return np.array(beats[::-1]) / FPS
