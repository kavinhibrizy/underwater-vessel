"""Build a clean pool of real South African 15-minute background windows.

Fixes vs bg_pool.py:
- Handles Windows conda mixed-DLL pyarrow loading cleanly via ctypes preload + pq.read_table.
- Excludes MinRes_ERROR rows (e.g. 8,684 rows in Richards Bay) and impossible >160 dB spikes (Bird Island).
- Avoids concatenating across >10-min duty-cycle gaps on sparse recorders; builds true clock-grid windows
  with stride=1 for sparse stations (Cape Recife, Riy Banks) and stride=5 for dense stations.

Output: $VESSEL_WORK/cache/bg_pool_clean.npz
"""
import ctypes
import glob
import os
import pathlib
import sys
import numpy as np
import pandas as pd

_lib_bin = pathlib.Path(sys.prefix) / "Library" / "bin"
if _lib_bin.exists():
    for _dll in ["arrow.dll", "arrow_compute.dll", "arrow_acero.dll",
                 "arrow_dataset.dll", "arrow_substrait.dll", "parquet.dll"]:
        _p = _lib_bin / _dll
        if _p.exists():
            try:
                ctypes.WinDLL(str(_p))
            except OSError:
                pass

import pyarrow.parquet as pq

WORK = os.environ.get("VESSEL_WORK", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "work"))
DATA = os.environ.get("VESSEL_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data"))

SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DATA, "South_African_Real_Acoustics", "acoustics")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(WORK, "cache", "bg_pool_clean.npz")

BANDS = ['31.6','39.8','50.1','63.1','79.4','100','125.9','158.5','199.5','251.2','316.2','398.1','501.2',
         '631','794.3','1000','1258.9','1584.9','1995.3','2511.9','3162.3','3981.1','5011.9','6309.6','7943.3']
COLS = ["TOL_" + b for b in BANDS]
W, MINVALID = 15, 11


def build_pool(src_dir=SRC, out_path=OUT):
    Xs, sites, recs, t0s, rec_names = [], [], [], [], []
    for f in sorted(glob.glob(os.path.join(src_dir, "*.parquet"))):
        d = pq.read_table(f, columns=["site", "recorder", "t", "dur", "file_kind"] + COLS).to_pandas()
        site_id = int(str(d.site.iloc[0]).split()[0])
        d = d[(d["dur"] >= 55) & (d["file_kind"] != "MinRes_ERROR")].copy()
        d["tm"] = pd.to_datetime(d["t"]).dt.round("min")
        for rec, g in d.groupby("recorder"):
            rec_names.append(f"{site_id}|{rec}")
            ri = len(rec_names) - 1
            g = g.drop_duplicates("tm").set_index("tm").sort_index()
            start = g.index[0].floor("15min")
            idx = pd.date_range(start, g.index[-1].ceil("15min"), freq="min", inclusive="left")
            a = g[COLS].reindex(idx).to_numpy(np.float32)
            valid = np.isfinite(a).all(1)
            # Use stride 15 on sparse hourly duty-cycled recorders (e.g. Cape Recife, Riy Banks)
            # or stride 5 on normal recorders, without gluing multi-minute gaps together.
            cs = np.concatenate([[0], np.cumsum(valid)])
            starts5 = np.arange(0, len(a) - W + 1, 5)
            nv5 = cs[starts5 + W] - cs[starts5]
            starts = starts5[nv5 >= MINVALID]
            mode = "clock-s5"
            if len(starts) < max(50, int(0.15 * len(g) / W)):
                # Try stride=1 on clock grid first (catches 13-min/hr aligned blocks)
                starts1 = np.arange(0, len(a) - W + 1, 1)
                nv1 = cs[starts1 + W] - cs[starts1]
                starts = starts1[(nv1 >= MINVALID) & valid[starts1]]
                mode = "clock-s1"
            if len(starts) < 50:
                # Fallback only for 5-on/5-off Fish Hoek: keep clock windows >= 8 valid min padded? No,
                # consecutive obs only within max 10-min gap so we never stitch across hours/days
                a_seq = g[COLS].to_numpy(np.float32)
                dt_min = np.diff(g.index.values.astype("int64") // 60_000_000_000)
                starts_ok = []
                for s in range(0, len(a_seq) - W + 1, 3):
                    if np.all(dt_min[s:s + W - 1] <= 10):
                        starts_ok.append(s)
                starts = np.array(starts_ok, dtype=np.int64)
                a = a_seq
                idx = g.index
                mode = "seq-gap<=10m"
            rng = np.random.default_rng(ri)
            if len(starts) > 30000:
                starts = np.sort(rng.choice(starts, 30000, replace=False))
            n = len(starts)
            win = np.stack([a[s:s + W] for s in starts]) if n else np.zeros((0, W, 25), np.float32)
            ok = np.isfinite(win).all(2).sum(1) >= (8 if mode == "clock-s1" else MINVALID)
            ok &= np.nanmin(np.where(np.isfinite(win), win, 999.0), axis=(1, 2)) > 0.0
            ok &= np.nanmax(np.where(np.isfinite(win), win, -999.0), axis=(1, 2)) < 160.0
            tt = idx.values[starts].astype("int64")
            Xs.append(win[ok])
            sites += [site_id] * int(ok.sum())
            recs += [ri] * int(ok.sum())
            t0s.append(tt[ok])
            print(f"{site_id:>2} {rec:42s} [{mode:12s}] windows={ok.sum():6d} of {n}", flush=True)

    X = np.concatenate(Xs)
    site = np.array(sites, np.int16)
    rec = np.array(recs, np.int16)
    t0 = np.concatenate(t0s)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, X=X, site=site, rec=rec, t0=t0, rec_names=np.array(rec_names))
    print(f"Saved clean pool {out_path}: shape={X.shape}, missing_win_frac={np.isnan(X).all(2).any(1).mean():.3f}")


if __name__ == "__main__":
    build_pool()
