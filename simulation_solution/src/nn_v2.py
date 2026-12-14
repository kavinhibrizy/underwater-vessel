"""Neural architectures & dropout-immune 6-channel spectrogram prep (nn_v2).

Includes:
  - prep_v2(X): 6 calibration-invariant, dropout-immune channels (N, 6, 15, 25)
  - SpecResBiGRU: 2D ResNet-SE + 2-layer BiGRU + Masked Attention + Physics/NMF Skip (multi-task)
  - AcousticTransformer: 2D Stem + 3-layer Transformer Encoder + Masked Attention + Physics/NMF Skip (multi-task)
  - TabResNet: Residual MLP on standardized 537 tabular acoustic features
"""
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn


def _safe_nanq(x, q, axis=1):
    with np.errstate(invalid="ignore", divide="ignore"):
        return vn.nanq(x, q, axis=axis)


def prep_v2(X, batch_size=25000):
    """(N, 15, 25) dB -> (N, 6, 15, 25) float32 calibration-invariant, dropout-immune channels."""
    N = len(X)
    if N > batch_size:
        out = np.empty((N, 6, 15, 25), dtype=np.float32)
        for s in range(0, N, batch_size):
            e = min(s + batch_size, N)
            out[s:e] = prep_v2(X[s:e], batch_size=batch_size + 1)
        return out
    X = np.asarray(X, dtype=np.float64)
    obs = np.isfinite(X)
    mok = obs.all(2)  # (N, 15)

    win_q25 = _safe_nanq(X.reshape(N, -1), 25, axis=1)[:, None, None]
    band_q25 = _safe_nanq(X, 25, axis=1)[:, None, :]
    band_q50 = _safe_nanq(X, 50, axis=1)[:, None, :]

    c0 = np.where(obs, np.clip((X - win_q25) / 10.0, -4.0, 6.0), 0.0)
    c1 = np.where(obs, np.clip((X - band_q25) / 10.0, -4.0, 6.0), 0.0)
    c2 = np.where(obs, np.clip((X - band_q50) / 10.0, -4.0, 6.0), 0.0)

    # Energy relative to Q25 floor per window (100% calibration invariant!)
    lin = np.where(obs, vn.db2lin(np.nan_to_num(X)), 0.0)
    q25_lin = np.nan_to_num(vn.db2lin(np.nan_to_num(band_q25)))
    floor_e = np.maximum(q25_lin.sum(2, keepdims=True), 1e-30)  # (N, 1, 1)
    c3 = np.where(obs, np.log10(np.maximum(lin / (floor_e / 25.0), 1e-3)) / 3.0, 0.0)
    c3 = np.clip(c3, -2.0, 3.0)

    # Temporal first-difference along valid minutes
    c4 = np.zeros_like(c0)
    d1 = X[:, 1:, :] - X[:, :-1, :]
    valid_d = obs[:, 1:, :] & obs[:, :-1, :]
    c4[:, 1:, :] = np.where(valid_d, np.clip(np.nan_to_num(d1) / 10.0, -3.0, 3.0), 0.0)

    c5 = obs.astype(np.float64)
    return np.stack([c0, c1, c2, c3, c4, c5], axis=1).astype(np.float32)


def fast_skip_features(X, batch_size=25000):
    """30 ultra-fast, 100% vectorized, calibration-invariant skip features for online NN training."""
    N = len(X)
    if N > batch_size:
        parts = [fast_skip_features(X[s:min(s + batch_size, N)], batch_size=batch_size + 1) for s in range(0, N, batch_size)]
        return np.vstack(parts)
    X = np.asarray(X, dtype=np.float64)
    obs = np.isfinite(X)
    mok = obs.all(2)
    nmin = np.maximum(mok.sum(1), 1)
    lin = np.where(obs, vn.db2lin(np.nan_to_num(X)), np.nan)
    tot_band = np.nansum(lin, 1)
    E = np.maximum(tot_band.sum(1), 1e-30)
    m_lin = np.nansum(lin, 2)

    cols = []
    for q in (15, 20, 25, 30, 40, 50):
        fl = _safe_nanq(lin, q, 1)
        fl_sum = fl.sum(1)
        if q != 50:
            cols.append(np.clip(1.0 - (fl_sum * nmin) / E, 0.0, 1.0))
        cols.append(np.nanmean(np.where(mok, np.clip(1.0 - fl_sum[:, None] / np.maximum(m_lin, 1e-30), 0.0, 1.0), np.nan), 1))
        if q in (15, 25, 40):
            cols.append(np.nanmean(np.where(mok[:, :, None], np.clip(1.0 - fl[:, None, :] / np.maximum(lin, 1e-30), 0.0, 1.0), np.nan), axis=(1, 2)))

    q25_lvl = _safe_nanq(X.reshape(N, -1), 25, 1)
    q50_lvl = _safe_nanq(X.reshape(N, -1), 50, 1)
    cols.append(q50_lvl - q25_lvl)

    for sl in (slice(0, 25), slice(9, 17), slice(20, 21)):
        m = np.where(mok, vn.lin2db(np.maximum(np.nansum(lin[:, :, sl], 2), 1e-30)), np.nan)
        m_min = np.nanmin(m, 1); m_max = np.nanmax(m, 1)
        m_med = _safe_nanq(m, 50, 1)
        up = m_max - m_med; dn = m_med - m_min
        cols.append(np.nanstd(m, 1))
        cols.append(up)
        cols.append(dn)
        cols.append(up / (dn + 0.5))
        mc = m - np.nanmean(m, 1, keepdims=True)
        cols.append(np.nansum(mc[:, 1:] * mc[:, :-1], 1) / (np.nansum(mc ** 2, 1) + 1e-9))

    bb_db = np.where(mok, vn.lin2db(np.maximum(m_lin, 1e-30)), np.nan)
    Xc = X - np.nanmean(X, 1, keepdims=True)
    bc = np.where(mok[:, :, None], (bb_db - np.nanmean(bb_db, 1, keepdims=True))[:, :, None], np.nan)
    cor = np.nansum(Xc * bc, 1) / np.sqrt(np.nansum(Xc ** 2, 1) * np.nansum(bc ** 2, 1) + 1e-9)
    cols.append(np.nan_to_num(np.nanmean(cor, 1)))

    # Fast SVD rank-12 ratio & entropy
    q25_b = _safe_nanq(X, 25, axis=1)
    X_ex = np.where(mok[:, :, None], np.maximum(X - q25_b[:, None, :], -3.0), 0.0)
    S = np.linalg.svd(X_ex, compute_uv=False)
    s2 = S ** 2
    s2_sum = np.maximum(s2.sum(1), 1e-9)
    cols.append((s2[:, 0] + s2[:, 1]) / s2_sum)
    p_s = s2 / s2_sum[:, None]
    cols.append(-np.sum(np.where(p_s > 1e-12, p_s * np.log(p_s + 1e-12), 0.0), axis=1))
    cols.append(nmin.astype(np.float64))
    cols.append((~mok[:, 0]).astype(np.float64))

    return np.nan_to_num(np.column_stack(cols)).astype(np.float32)


class SEBlock2d(nn.Module):
    def __init__(self, ch, r=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, max(8, ch // r)),
            nn.SiLU(),
            nn.Linear(max(8, ch // r), ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        w = self.fc(x).view(x.size(0), x.size(1), 1, 1)
        return x * w


class ResBlock2d(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.se = SEBlock2d(cout)
        self.skip = nn.Identity() if (cin == cout and stride == (1, 1)) else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride=stride, bias=False), nn.BatchNorm2d(cout)
        )

    def forward(self, x):
        h = F.silu(self.bn1(self.conv1(x)))
        h = self.se(self.bn2(self.conv2(h)))
        return F.silu(h + self.skip(x))


class SpecResBiGRU(nn.Module):
    """2D ResNet-SE over frequency x time -> 2-layer BiGRU -> Masked Attn + Physics Skip -> Multi-Task."""

    def __init__(self, n_phys=0):
        super().__init__()
        self.stem = nn.Sequential(
            ResBlock2d(6, 24, stride=(1, 1)),
            ResBlock2d(24, 48, stride=(1, 2)),   # freq: 25 -> 13
            ResBlock2d(48, 64, stride=(1, 2)),   # freq: 13 -> 7
        )
        self.t_proj = nn.Sequential(
            nn.Linear(64 * 7 + 6, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
        )
        self.gru = nn.GRU(96, 64, num_layers=2, batch_first=True, bidirectional=True, dropout=0.15)
        self.attn = nn.Sequential(nn.Linear(128, 48), nn.Tanh(), nn.Linear(48, 1))
        self.n_phys = n_phys
        if n_phys > 0:
            self.phys_net = nn.Sequential(
                nn.Linear(n_phys, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(128, 96), nn.LayerNorm(96), nn.SiLU(),
            )
            in_head = 128 * 3 + 96
        else:
            in_head = 128 * 3
        self.head = nn.Sequential(
            nn.Linear(in_head, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.out_min = nn.Linear(64, 1)
        self.out_eng = nn.Linear(64, 1)
        self.out_cls = nn.Linear(64, 1)

    def forward(self, x_img, x_phys=None):
        b = x_img.size(0)
        z = self.stem(x_img)  # (b, 64, 15, 7)
        z = z.permute(0, 2, 1, 3).reshape(b, 15, -1)
        m_summary = x_img.mean(dim=3).permute(0, 2, 1)
        seq = self.t_proj(torch.cat([z, m_summary], dim=2))
        out, _ = self.gru(seq)  # (b, 15, 128)

        mask = x_img[:, 5, :, 0] > 0.5  # (b, 15)
        logits = self.attn(out).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(-1)
        h_attn = (out * w).sum(dim=1)
        m_f = mask.unsqueeze(-1).float()
        h_mean = (out * m_f).sum(dim=1) / torch.clamp(m_f.sum(dim=1), min=1.0)
        h_max = out.masked_fill(~mask.unsqueeze(-1), -1e9).amax(dim=1)
        feats = [h_attn, h_mean, h_max]
        if self.n_phys > 0 and x_phys is not None:
            feats.append(self.phys_net(x_phys))
        h = self.head(torch.cat(feats, dim=1))
        return (
            torch.sigmoid(self.out_min(h)[:, 0]),
            torch.sigmoid(self.out_eng(h)[:, 0]),
            self.out_cls(h)[:, 0],
        )


class AcousticTransformer(nn.Module):
    """2D Conv Stem -> 15-token Transformer Encoder with Masked Pooling + Physics Skip."""

    def __init__(self, n_phys=0, d_model=96, nhead=4, nlayers=2):
        super().__init__()
        self.stem = nn.Sequential(
            ResBlock2d(6, 24, stride=(1, 1)),
            ResBlock2d(24, 48, stride=(1, 2)),
            ResBlock2d(48, 48, stride=(1, 2)),
        )
        self.tok_proj = nn.Sequential(
            nn.Linear(48 * 7 + 6, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 15, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=192,
            dropout=0.15, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.attn = nn.Sequential(nn.Linear(d_model, 48), nn.Tanh(), nn.Linear(48, 1))
        self.n_phys = n_phys
        if n_phys > 0:
            self.phys_net = nn.Sequential(
                nn.Linear(n_phys, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.15),
                nn.Linear(128, 96), nn.LayerNorm(96), nn.SiLU(),
            )
            in_head = d_model * 3 + 96
        else:
            in_head = d_model * 3
        self.head = nn.Sequential(
            nn.Linear(in_head, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(128, 64), nn.SiLU(),
        )
        self.out_min = nn.Linear(64, 1)
        self.out_eng = nn.Linear(64, 1)
        self.out_cls = nn.Linear(64, 1)

    def forward(self, x_img, x_phys=None):
        b = x_img.size(0)
        z = self.stem(x_img).permute(0, 2, 1, 3).reshape(b, 15, -1)
        m_summary = x_img.mean(dim=3).permute(0, 2, 1)
        tok = self.tok_proj(torch.cat([z, m_summary], dim=2)) + self.pos_emb
        mask = x_img[:, 5, :, 0] > 0.5
        out = self.encoder(tok, src_key_padding_mask=~mask)

        logits = self.attn(out).squeeze(-1).masked_fill(~mask, -1e9)
        w = torch.softmax(logits, dim=1).unsqueeze(-1)
        h_attn = (out * w).sum(dim=1)
        m_f = mask.unsqueeze(-1).float()
        h_mean = (out * m_f).sum(dim=1) / torch.clamp(m_f.sum(dim=1), min=1.0)
        h_max = out.masked_fill(~mask.unsqueeze(-1), -1e9).amax(dim=1)
        feats = [h_attn, h_mean, h_max]
        if self.n_phys > 0 and x_phys is not None:
            feats.append(self.phys_net(x_phys))
        h = self.head(torch.cat(feats, dim=1))
        return (
            torch.sigmoid(self.out_min(h)[:, 0]),
            torch.sigmoid(self.out_eng(h)[:, 0]),
            self.out_cls(h)[:, 0],
        )


class TabResNet(nn.Module):
    """Residual Tabular MLP for 537 acoustic + NMF + MCRA + SVD features."""

    def __init__(self, in_dim, hid=256):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hid), nn.LayerNorm(hid), nn.SiLU())
        self.block1 = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(hid, hid), nn.LayerNorm(hid),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.SiLU(), nn.Dropout(0.20),
            nn.Linear(hid, hid), nn.LayerNorm(hid),
        )
        self.head = nn.Sequential(nn.Linear(hid, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, x):
        h = self.in_proj(x)
        h = F.silu(h + self.block1(h))
        h = F.silu(h + self.block2(h))
        return torch.sigmoid(self.head(h)[:, 0])


@torch.no_grad()
def predict_seq_tta(model, X_img, X_phys=None, batch_size=2048):
    """Time-flip TTA inference for SpecResBiGRU / AcousticTransformer. Returns minute share preds."""
    model.eval()
    preds = []
    n = len(X_img)
    for i in range(0, n, batch_size):
        xb = torch.from_numpy(X_img[i:i + batch_size])
        pb = torch.from_numpy(X_phys[i:i + batch_size]) if X_phys is not None else None
        p1, _, _ = model(xb, pb)
        xb_flip = torch.flip(xb, [2])
        # Flip channel 4 (d1) sign & align causal diff cleanly via simple mirror: wait,
        # channel 4 has X[t]-X[t-1] at t, flipping reverses time! Recompute c4 or keep flip?
        # Even simpler: keep forward + flip on channels [0,1,2,3,5], negate & shift c4:
        # Actually, recomputing or negating c4[1:]->c4[:-1] is exact:
        c4 = xb[:, 4, :, :]
        c4_rev = torch.zeros_like(c4)
        c4_rev[:, 1:, :] = -torch.flip(c4[:, 1:, :], [1])
        xb_flip[:, 4, :, :] = c4_rev
        p2, _, _ = model(xb_flip, pb)
        preds.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(preds)
