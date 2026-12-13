import copy
import numpy as np
import torch
from torch import nn
from ..common import data
from ..common.features import log_mel, FPS
from ..tempo_change.stretch import stretch
from .model import frame_labels

DILATIONS = (1, 2, 4, 8, 16)
CHANNELS, KERNEL = 32, 5
STEPS, BATCH, CROP = 3000, 16, 688
CHECK_EVERY = 100


# fix every random generator and use one CPU thread, so a rerun gives the same numbers
def set_seed(seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


# network input: the 40 log-mel bands of one clip, each band shifted to mean 0 and scaled to spread 1
def features(x):
    m = log_mel(x).astype(np.float32)
    return (m - m.mean(1, keepdims=True)) / (m.std(1, keepdims=True) + 1e-6)


# the temporal convolutional network: n_out is 1 for beats only, 2 for beats and downbeats
def build_tcn(n_out=1):
    layers, channels = [], 40
    for d in DILATIONS:
        # dilated convolution: looks at 5 frames spaced d apart; the padding keeps one output per input frame
        layers += [nn.Conv1d(channels, CHANNELS, KERNEL, dilation=d, padding=d * (KERNEL - 1) // 2),
                   # ELU non-linearity, and dropout (10% of values set to 0 in training) against overfitting
                   nn.ELU(), nn.Dropout(0.1)]
        channels = CHANNELS
    # output layer: mixes the 32 channels of each frame into one score (logit) per output
    layers.append(nn.Conv1d(CHANNELS, n_out, 1))
    return nn.Sequential(*layers)


# how many input frames one output frame can see
def receptive_field():
    return 1 + (KERNEL - 1) * sum(DILATIONS)


# the clips the MLP was trained on (16 per genre from train + valid)
def training_tracks(per_genre=16):
    pool = data.split("train") + data.split("valid")
    return [t for g in sorted({data.genre(t) for t in pool}) for t in [u for u in pool if data.genre(u) == g][:per_genre]]


# one training example: features, frame targets, and a mask that is 0 where we have no annotation
def example(x, beats, pos, n_out):
    f = features(x)
    n = f.shape[1]
    y = np.zeros((n_out, n), dtype=np.float32)
    mask = np.ones((n_out, n), dtype=np.float32)
    y[0] = frame_labels(beats, n)[:n]
    if n_out == 2:
        if pos is None or pos.max() < 2:
            mask[1] = 0
        else:
            y[1] = frame_labels(beats[pos == 1], n)[:n]
    return f, y, mask


# load clips and turn them into examples; "copies" adds time-stretched versions of each clip
def load_examples(tracks, n_out=1, copies=0, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in tracks:
        try:
            x = data.load_audio(data.audio_path(t))
        except ValueError:
            print("skipped unreadable", t)
            continue
        beats, pos = data.load_beats(t)
        out.append(example(x, beats, pos, n_out))
        for _ in range(copies):
            # a factor above 1 makes the clip faster, so every beat comes earlier: time / factor
            factor = rng.uniform(0.8, 1.2)
            out.append(example(stretch(x, factor), beats / factor, pos, n_out))
    return out


# cut a random window of about 8 s from a random clip, BATCH times
def random_batch(examples, rng):
    xs, ys, ms = [], [], []
    for i in rng.integers(len(examples), size=BATCH):
        f, y, m = examples[i]
        s = rng.integers(max(1, f.shape[1] - CROP + 1))
        xs.append(f[:, s:s + CROP]); ys.append(y[:, s:s + CROP]); ms.append(m[:, s:s + CROP])
    return (torch.from_numpy(np.stack(a)) for a in (xs, ys, ms))


# binary cross-entropy averaged over the annotated frames: large when the network is confidently wrong
def loss_fn(logits, y, mask):
    per_frame = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (per_frame * mask).sum() / mask.sum()


# mean loss over whole held-out clips, with dropout switched off
def validation_loss(model, examples):
    model.eval()
    with torch.no_grad():
        losses = [loss_fn(model(torch.from_numpy(f)[None]), torch.from_numpy(y)[None], torch.from_numpy(m)[None]).item()
                  for f, y, m in examples]
    return float(np.mean(losses))


# train for a fixed number of steps and keep the weights that did best on the held-out clips
def train(tracks, n_out=1, copies=0, seed=0, steps=STEPS):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    # every 10th clip is held out (never stretched) to decide which weights to keep
    held_out = tracks[::10]
    val = load_examples(held_out, n_out)
    examples = load_examples([t for t in tracks if t not in held_out], n_out, copies, seed)
    model = build_tcn(n_out)
    optimiser = torch.optim.Adam(model.parameters(), lr=2e-3)
    best = (np.inf, None, 0)
    for step in range(1, steps + 1):
        model.train()
        x, y, mask = random_batch(examples, rng)
        optimiser.zero_grad()
        loss_fn(model(x), y, mask).backward()
        optimiser.step()
        if step % CHECK_EVERY == 0 or step == steps:
            v = validation_loss(model, val)
            if v < best[0]:
                best = (v, copy.deepcopy(model.state_dict()), step)
            print(f"step {step} validation loss {v:.4f}", flush=True)
    model.load_state_dict(best[1])
    print(f"kept step {best[2]} (validation loss {best[0]:.4f}), {len(examples)} training clips")
    return model.eval()


# network output for one clip: a probability between 0 and 1 for every frame (one row per output)
def activation(model, x):
    with torch.no_grad():
        return torch.sigmoid(model(torch.from_numpy(features(x))[None]))[0].numpy()
