"""Shared CNN pieces: input preparation, network, batched prediction with time-flip TTA."""
import numpy as np
import torch, torch.nn as nn


def prep(X):
    """dB window -> 4 channels: level minus window median, level minus per-band min, broadband-normalised, mask."""
    X = np.asarray(X, np.float32)
    obs = np.isfinite(X)
    med = np.nanmedian(X.reshape(len(X), -1), 1)[:, None, None]
    c1 = np.where(obs, X - med, 0) / 10
    c2 = np.where(obs, X - np.nanmin(X, 1, keepdims=True), 0) / 10
    lin = np.where(obs, 10 ** (np.nan_to_num(X) / 10), 0)
    E = lin.sum((1, 2), keepdims=True) + 1e-30
    c3 = lin / E * obs.all(2, keepdims=True).sum(1, keepdims=True)  # fraction of energy per cell x n_minutes
    c3 = np.log10(c3 + 1e-6) / 3
    return np.stack([c1, c2, c3, obs.astype(np.float32)], 1).astype(np.float32)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.c = nn.Sequential(
            nn.Conv2d(4, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, (3, 3), padding=1, stride=(1, 2)), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 96, 3, padding=1, stride=(1, 2)), nn.BatchNorm2d(96), nn.GELU())
        s.t = nn.Sequential(nn.Conv1d(96 * 7, 128, 3, padding=1), nn.GELU(), nn.Conv1d(128, 128, 3, padding=2, dilation=2), nn.GELU())
        s.h = nn.Sequential(nn.Linear(256, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(s, x):
        z = s.c(x)  # (n, 96, 15, 7)
        z = z.permute(0, 1, 3, 2).reshape(len(x), -1, 15)
        z = s.t(z)
        z = torch.cat([z.mean(2), z.amax(2)], 1)
        return torch.sigmoid(s.h(z)[:, 0])


@torch.no_grad()
def predict(m, X):
    m.eval(); out = []
    for i in range(0, len(X), 4096):
        xb = torch.from_numpy(X[i:i + 4096])
        out.append(((m(xb) + m(torch.flip(xb, [2]))) / 2).numpy())
    return np.concatenate(out)


