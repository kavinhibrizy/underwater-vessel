"""Generate & cache sim_v2 200k training dataset, fold-safe NMF/VTUAD features, Test features, and 4 stress tests."""
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vn
import sim_v2
import features_v2

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
WORK = os.environ.get("VESSEL_WORK", os.path.join(BASE, "work"))
DATA = os.environ.get("VESSEL_DATA", os.path.join(BASE, "data"))
CACHE = os.path.join(WORK, "cache")
os.makedirs(CACHE, exist_ok=True)


def run():
    t0 = time.time()
    P = np.load(os.path.join(CACHE, "bg_pool_clean.npz"))
    PX, PS = P["X"], P["site"]
    R = np.load(os.path.join(DATA, "vtuad", "vtuad_strict_vessel_refs.npz"), allow_pickle=True)
    refs, ref_group, ref_clip = list(R["refs"]), R["group"], R["clip"]

    # 1. Fit 5 strictly leak-free fold dictionaries (hold_fold=0..4)
    dicts_list = []
    for k in range(5):
        dk = features_v2.fit_dictionaries(PX, PS, refs, ref_group, hold_fold=k, n_bg=16, n_ves=16, seed=100 + k)
        dicts_list.append(dk)
    with open(os.path.join(CACHE, "dicts_5fold.pkl"), "wb") as fh:
        pickle.dump(dicts_list, fh)
    print(f"Fitted 5 fold-safe dictionaries in {time.time() - t0:.1f}s", flush=True)

    # 2. Generate 200k sim_v2 windows
    t1 = time.time()
    rng = np.random.default_rng(2026)
    X, y, site, src, ratio, yall, reg_id = sim_v2.generate_v2(
        PX, PS, 200000, rng, refs=refs, ref_group=ref_group, ref_clip=ref_clip,
        p_zero=0.18, lo=-20.0, hi=16.0, p_bell_regime=0.70, p_stitch_regime=0.15, p_smooth_regime=0.15,
        p_multi=(0.45, 0.38, 0.17), p_bgchan=0.60, p_bg_dropout=0.14, label="minute", return_all=True
    )
    print(f"Generated 200k sim_v2 in {time.time() - t1:.1f}s | y_min mean={y.mean():.4f} std={y.std():.4f} frac0={(y==0).mean():.3f}", flush=True)

    # 3. Extract F_base once + F_dict per fold
    t2 = time.time()
    F_base, names_base, cache = features_v2.extract_base_features(X)
    assert np.isfinite(F_base).all(), "Non-finite values in F_base!"
    print(f"Extracted F_base {F_base.shape} in {time.time() - t2:.1f}s", flush=True)

    # Test invariance quickly on first 100 rows
    Fb_sh, _, c_sh = features_v2.extract_base_features(X[:100] + 20.0)
    Fd0, names_dict = features_v2.extract_dict_features({"lin_norm": cache["lin_norm"][:100], "mok": cache["mok"][:100], "exc_unit": cache["exc_unit"][:100]}, dicts_list[0])
    Fd0_sh, _ = features_v2.extract_dict_features(c_sh, dicts_list[0])
    inv_diff = max(float(np.max(np.abs(F_base[:100] - Fb_sh))), float(np.max(np.abs(Fd0 - Fd0_sh))))
    print(f"Invariance test (+20 dB shift) max abs diff = {inv_diff:.3e}", flush=True)
    assert inv_diff < 1e-3, f"Invariance broken: {inv_diff}"

    t3 = time.time()
    F_dict_folds = np.empty((5, len(X), len(names_dict)), dtype=np.float32)
    for k in range(5):
        Fdk, _ = features_v2.extract_dict_features(cache, dicts_list[k])
        assert np.isfinite(Fdk).all()
        F_dict_folds[k] = Fdk
    print(f"Extracted 5-fold F_dict {F_dict_folds.shape} in {time.time() - t3:.1f}s", flush=True)

    np.savez(
        os.path.join(CACHE, "syn_v2_200k.npz"),
        X=X, y=y, site=site, src=src, ratio=ratio, yall=yall, reg_id=reg_id,
        F_base=F_base, F_dict_folds=F_dict_folds,
        names_base=np.array(names_base), names_dict=np.array(names_dict),
    )
    print(f"Saved syn_v2_200k.npz", flush=True)

    # 4. Precompute Test.csv features across 5 fold dictionaries (inference only!)
    T = pd.read_csv(os.path.join(DATA, "Test.csv"), dtype={"ID": str})
    XT = T.drop(columns="ID").to_numpy(np.float64).reshape(-1, 15, 25)
    FT_base, _, cache_T = features_v2.extract_base_features(XT)
    FT_dict_folds = np.stack([features_v2.extract_dict_features(cache_T, dicts_list[k])[0] for k in range(5)], axis=0)
    assert np.isfinite(FT_base).all() and np.isfinite(FT_dict_folds).all()
    np.savez(os.path.join(CACHE, "test_features_v2.npz"), XT=XT.astype(np.float32), F_base=FT_base, F_dict_folds=FT_dict_folds)
    print(f"Saved test_features_v2.npz", flush=True)

    # 5. Build 4 Stress-Test Evaluation Suites (N=10,000 each)
    # 5a. Real SA unmodified zeros (1,000 per station)
    rng_s = np.random.default_rng(777)
    idx_sa, st_sa = [], []
    for s in np.unique(PS):
        si = np.where(PS == s)[0]
        pick = rng_s.choice(si, min(1000, len(si)), replace=False)
        idx_sa.append(pick)
    idx_sa = np.concatenate(idx_sa)
    X_sa = PX[idx_sa].copy()
    st_sa = PS[idx_sa]
    Fb_sa, _, c_sa = features_v2.extract_base_features(X_sa)
    Fd_sa = np.stack([features_v2.extract_dict_features(c_sa, dicts_list[k])[0] for k in range(5)], axis=0)
    np.savez(os.path.join(CACHE, "stress_real_sa.npz"), X=X_sa, y=np.zeros(len(X_sa), np.float32), site=st_sa, F_base=Fb_sa, F_dict_folds=Fd_sa)

    # 5b. Heavy downward-dropout stress (p_bg_dropout=1.0, p_zero=0.50)
    Xd, yd, std, srcd, _, yalld, _ = sim_v2.generate_v2(
        PX, PS, 10000, np.random.default_rng(888), refs=refs, ref_group=ref_group, ref_clip=ref_clip,
        p_zero=0.50, lo=-20.0, hi=14.0, p_bg_dropout=1.0, p_bgchan=0.50, label="minute", return_all=True)
    Fbd, _, cd = features_v2.extract_base_features(Xd)
    Fdd = np.stack([features_v2.extract_dict_features(cd, dicts_list[k])[0] for k in range(5)], axis=0)
    np.savez(os.path.join(CACHE, "stress_dropout.npz"), X=Xd, y=yd, site=std, src=srcd, yall=yalld, F_base=Fbd, F_dict_folds=Fdd)

    # 5c. Pure smooth whole-window CPA passages
    Xsm, ysm, stsm, srcsm, _, yallsm, _ = sim_v2.generate_v2(
        PX, PS, 10000, np.random.default_rng(889), refs=refs, ref_group=ref_group, ref_clip=ref_clip,
        p_zero=0.45, lo=-28.0, hi=10.0, p_bell_regime=0.0, p_stitch_regime=0.0, p_smooth_regime=1.0,
        p_bg_dropout=0.05, label="minute", return_all=True)
    Fbsm, _, csm = features_v2.extract_base_features(Xsm)
    Fdsm = np.stack([features_v2.extract_dict_features(csm, dicts_list[k])[0] for k in range(5)], axis=0)
    np.savez(os.path.join(CACHE, "stress_smooth.npz"), X=Xsm, y=ysm, site=stsm, src=srcsm, yall=yallsm, F_base=Fbsm, F_dict_folds=Fdsm)

    # 5d. Pure v9-style stitched clips
    Xv9, yv9, stv9, srcv9, _, yallv9 = vn.generate(
        PX, PS, 10000, np.random.default_rng(890), refs=refs, ref_group=ref_group, ref_clip=ref_clip,
        p_param=0.2, p_zero=0.35, lo=-25, hi=25, p_stitch=0.7, p_multi=(0.5, 0.3, 0.2), label="minute", return_all=True)
    Fbv9, _, cv9 = features_v2.extract_base_features(Xv9)
    Fdv9 = np.stack([features_v2.extract_dict_features(cv9, dicts_list[k])[0] for k in range(5)], axis=0)
    np.savez(os.path.join(CACHE, "stress_v9.npz"), X=Xv9, y=yv9, site=stv9, src=srcv9, yall=yallv9, F_base=Fbv9, F_dict_folds=Fdv9)
    print(f"All datasets & stress suites built in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    run()
