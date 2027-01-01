"""Benchmark & train Meta FAIR facebook/universal-brain-base (requires [ubm] extra).

Modes:
  --mode cv        5-fold video-grouped CV (Ridge probes, frozen attentive head, 2-stage LP-FT)
  --mode full      Full-1000-video training -> saves checkpoints & ubm_scores.npz
  --mode both      Run both CV and full-train (default)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from eeg_av_retrieval.dsp import preprocess_eeg_for_ubm
from eeg_av_retrieval.io import ALL_SUBJECTS, CANDIDATE_IDS, CHANNELS, load_test_subject, load_train_subject
from eeg_av_retrieval.models.ubm_adapter import (
    cosine_sim_centred,
    dual_ridge_predict,
    get_mni_positions,
    train_frozen_ubm_head,
    train_lpft_ubm,
)
from eeg_av_retrieval.ranking import csls_assignment_rankings, fuse_scores, log_sinkhorn, rank_candidates, retrieval_metrics, row_zscore
from eeg_av_retrieval.stimulus import make_audio_summary_pca

ROOT = Path(__file__).resolve().parents[1]


def _make_folds(n_folds: int = 5, seed: int = 2026) -> list[np.ndarray]:
    perm = np.random.default_rng(seed).permutation(np.arange(1, 1001))
    return [np.sort(chunk) for chunk in np.array_split(perm, n_folds)]


def _eval_cv(oof: dict[str, np.ndarray], labels: dict[str, np.ndarray], cands: dict[str, np.ndarray]) -> dict[str, float]:
    out = {}
    for tag, fn in [
        ("indep", rank_candidates),
        ("csls", lambda s, c: csls_assignment_rankings(s, c, k=1)),
        ("sink035", lambda s, c: rank_candidates(log_sinkhorn(s, tau=0.35, iters=50), c)),
    ]:
        ms = [retrieval_metrics(fn(oof[k], cands[k]), labels[k]) for k in oof]
        out[f"{tag}_top1"] = float(np.mean([m["top1"] for m in ms]))
        out[f"{tag}_top5"] = float(np.mean([m["top5"] for m in ms]))
        out[f"{tag}_mrr"] = float(np.mean([m["mrr"] for m in ms]))
    return out


def _extract_features(data_root: Path, cache_dir: Path, pos: np.ndarray, device: str):
    from universal_brain import load_encoder

    cache_dir.mkdir(parents=True, exist_ok=True)
    ids_all, x_trn, x_tst, tok_trn, tok_tst, reg_trn, reg_tst = {}, {}, {}, {}, {}, {}, {}
    need_x = not all((cache_dir / f"{s}_trn_x.npy").exists() and (cache_dir / f"{s}_tst_x.npy").exists() for s in ALL_SUBJECTS)
    if need_x:
        print("Preprocessing EEG @200 Hz for universal-brain-base ...", flush=True)
        for s in ALL_SUBJECTS:
            tr = load_train_subject(data_root, s)
            te = load_test_subject(data_root, s)
            ids_all[s] = tr.video_ids
            x_trn[s] = preprocess_eeg_for_ubm(tr.eeg)
            x_tst[s] = preprocess_eeg_for_ubm(te.eeg)
            np.save(cache_dir / f"{s}_trn_ids.npy", ids_all[s])
            np.save(cache_dir / f"{s}_trn_x.npy", x_trn[s].astype(np.float16))
            np.save(cache_dir / f"{s}_tst_x.npy", x_tst[s].astype(np.float16))
    else:
        for s in ALL_SUBJECTS:
            ids_all[s] = np.load(cache_dir / f"{s}_trn_ids.npy")
            x_trn[s] = np.load(cache_dir / f"{s}_trn_x.npy").astype(np.float32)
            x_tst[s] = np.load(cache_dir / f"{s}_tst_x.npy").astype(np.float32)

    need_tok = not all((cache_dir / f"{s}_trn_tok.npy").exists() and (cache_dir / f"{s}_tst_tok.npy").exists() for s in ALL_SUBJECTS)
    if need_tok:
        enc = load_encoder("base", device="eeg", progress=False).to(device).eval()
        pos_t = torch.as_tensor(pos, dtype=torch.float32, device=device)

        def _enc_arr(arr: np.ndarray, batch: int = 128):
            tks, rgs = [], []
            with torch.no_grad():
                for i in range(0, len(arr), batch):
                    xb = torch.as_tensor(arr[i:i + batch], dtype=torch.float32, device=device)
                    pb = pos_t[None].expand(len(xb), -1, -1)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        enc.representation = "tokens"
                        tk = enc(x=xb, channel_positions=pb)
                        enc.representation = "registers"
                        rg = enc(x=xb, channel_positions=pb)
                    tks.append(tk.to(torch.float16).cpu().numpy())
                    rgs.append(rg.to(torch.float16).cpu().numpy())
            return np.concatenate(tks), np.concatenate(rgs)

        for s in ALL_SUBJECTS:
            tok_trn[s], reg_trn[s] = _enc_arr(x_trn[s])
            tok_tst[s], reg_tst[s] = _enc_arr(x_tst[s])
            np.save(cache_dir / f"{s}_trn_tok.npy", tok_trn[s])
            np.save(cache_dir / f"{s}_tst_tok.npy", tok_tst[s])
            np.save(cache_dir / f"{s}_trn_reg.npy", reg_trn[s])
            np.save(cache_dir / f"{s}_tst_reg.npy", reg_tst[s])
        del enc
        torch.cuda.empty_cache()
    else:
        for s in ALL_SUBJECTS:
            tok_trn[s] = np.load(cache_dir / f"{s}_trn_tok.npy")
            tok_tst[s] = np.load(cache_dir / f"{s}_tst_tok.npy")
            reg_trn[s] = np.load(cache_dir / f"{s}_trn_reg.npy")
            reg_tst[s] = np.load(cache_dir / f"{s}_tst_reg.npy")
    return ids_all, (x_trn, x_tst), (tok_trn, tok_tst), (reg_trn, reg_tst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "features" / "ubm_cache")
    ap.add_argument("--out-weights", type=Path, default=ROOT / "weights" / "ubm_lpft_joint")
    ap.add_argument("--out-scores", type=Path, default=ROOT / "scores" / "ubm_scores.npz")
    ap.add_argument("--out-json", type=Path, default=ROOT / "results" / "ubm_cv_run.json")
    ap.add_argument("--mode", choices=("cv", "full", "both"), default="both")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ubm_cfg = json.loads((ROOT / "configs" / "ubm.json").read_text(encoding="utf-8"))
    t0 = time.time()
    pos = get_mni_positions()
    ids_all, (x_trn, x_tst), (tok_trn, tok_tst), (reg_trn, reg_tst) = _extract_features(
        args.data_root, args.cache_dir, pos, args.device,
    )
    vf_raw = np.load(ROOT / "features" / "audio_features_50hz.npy", allow_pickle=False)
    clip_raw = np.load(ROOT / "features" / "clip_embeddings.npy", allow_pickle=False)
    cv_results: dict[str, dict[str, float]] = {}

    if args.mode in ("cv", "both"):
        folds = _make_folds(5, seed=2026)
        fold_labels, fold_cands = {}, {}
        for fi, val_ids in enumerate(folds):
            for s in ALL_SUBJECTS:
                vm = np.isin(ids_all[s], val_ids)
                key = f"{s}__f{fi}"
                fold_labels[key] = ids_all[s][vm]
                fold_cands[key] = np.unique(fold_labels[key])

        for fname, getter in [
            ("tok_mean_time", lambda s: tok_trn[s].astype(np.float32).reshape(len(tok_trn[s]), len(CHANNELS), 6, 768).mean(2).reshape(len(tok_trn[s]), -1)),
            ("tok_mean_chan", lambda s: tok_trn[s].astype(np.float32).reshape(len(tok_trn[s]), len(CHANNELS), 6, 768).mean(1).reshape(len(tok_trn[s]), -1)),
            ("registers", lambda s: reg_trn[s].astype(np.float32).reshape(len(reg_trn[s]), -1)),
        ]:
            ov, oa = {}, {}
            for fi, val_ids in enumerate(folds):
                fit_ids = np.setdiff1d(np.arange(1, 1001), val_ids)
                a_sum = make_audio_summary_pca(vf_raw, fit_ids, k=64)
                for s in ALL_SUBJECTS:
                    fs = getter(s)
                    vm = np.isin(ids_all[s], val_ids)
                    key = f"{s}__f{fi}"
                    pv = dual_ridge_predict(fs[~vm], clip_raw[ids_all[s][~vm] - 1], fs[vm])
                    pa = dual_ridge_predict(fs[~vm], a_sum[ids_all[s][~vm] - 1], fs[vm])
                    ov[key] = cosine_sim_centred(pv, clip_raw, fold_cands[key])
                    oa[key] = cosine_sim_centred(pa, a_sum, fold_cands[key])
            cv_results[f"UBM_ridge_{fname}_clip"] = _eval_cv(ov, fold_labels, fold_cands)
            cv_results[f"UBM_ridge_{fname}_aud"] = _eval_cv(oa, fold_labels, fold_cands)

        ofv, ofa, ofj = {}, {}, {}
        for fi, val_ids in enumerate(folds):
            fit_ids = np.setdiff1d(np.arange(1, 1001), val_ids)
            jv, ja = train_frozen_ubm_head(tok_trn, tok_tst, ids_all, fit_ids, val_ids, clip_raw, vf_raw, use_audio=True, seed=fi, device=args.device)
            for s in ALL_SUBJECTS:
                key = f"{s}__f{fi}"
                ofv[key], ofa[key], ofj[key] = jv[s], ja[s], 0.5 * row_zscore(jv[s]) + 0.5 * row_zscore(ja[s])
        cv_results["UBM_frozen_joint_vis"] = _eval_cv(ofv, fold_labels, fold_cands)
        cv_results["UBM_frozen_joint_aud"] = _eval_cv(ofa, fold_labels, fold_cands)
        cv_results["UBM_frozen_joint_vis+aud"] = _eval_cv(ofj, fold_labels, fold_cands)

        olv, ola, olj = {}, {}, {}
        for fi, val_ids in enumerate(folds):
            fit_ids = np.setdiff1d(np.arange(1, 1001), val_ids)
            lv, la, lj, _ = train_lpft_ubm(
                x_trn, x_tst, ids_all, pos, fit_ids, val_ids, clip_raw, vf_raw,
                seed=fi, max_epochs=ubm_cfg["lpft"]["max_epochs"], patience=ubm_cfg["lpft"]["patience"], device=args.device,
            )
            for s in ALL_SUBJECTS:
                key = f"{s}__f{fi}"
                olv[key], ola[key], olj[key] = lv[s], la[s], lj[s]
        cv_results["UBM_lpft_vis"] = _eval_cv(olv, fold_labels, fold_cands)
        cv_results["UBM_lpft_aud"] = _eval_cv(ola, fold_labels, fold_cands)
        cv_results["UBM_lpft_joint"] = _eval_cv(olj, fold_labels, fold_cands)

    if args.mode in ("full", "both"):
        args.out_weights.mkdir(parents=True, exist_ok=True)
        args.out_scores.parent.mkdir(parents=True, exist_ok=True)
        all_ids = np.arange(1, 1001, dtype=np.int64)
        frz_v, frz_a = [], []
        for sd in ubm_cfg["frozen_seeds"]:
            vs, a_s = train_frozen_ubm_head(tok_trn, tok_tst, ids_all, all_ids, None, clip_raw, vf_raw, use_audio=True, seed=sd, device=args.device)
            frz_v.append(vs)
            frz_a.append(a_s)
        ufv = {s: fuse_scores([m[s] for m in frz_v]) for s in ALL_SUBJECTS}
        ufa = {s: fuse_scores([m[s] for m in frz_a]) for s in ALL_SUBJECTS}
        ufj = {s: 0.5 * row_zscore(ufv[s]) + 0.5 * row_zscore(ufa[s]) for s in ALL_SUBJECTS}

        ft_v, ft_a, ft_j = [], [], []
        for sd in ubm_cfg["lpft"]["seeds"]:
            lv, la, lj, state = train_lpft_ubm(
                x_trn, x_tst, ids_all, pos, all_ids, None, clip_raw, vf_raw,
                seed=sd, max_epochs=ubm_cfg["lpft"]["max_epochs"], patience=ubm_cfg["lpft"]["patience"], device=args.device,
            )
            torch.save(state, args.out_weights / f"lpft_seed{sd}.pt")
            ft_v.append(lv)
            ft_a.append(la)
            ft_j.append(lj)
        utv = {s: fuse_scores([m[s] for m in ft_v]) for s in ALL_SUBJECTS}
        uta = {s: fuse_scores([m[s] for m in ft_a]) for s in ALL_SUBJECTS}
        utj = {s: 0.5 * row_zscore(utv[s]) + 0.5 * row_zscore(uta[s]) for s in ALL_SUBJECTS}

        np.savez(
            args.out_scores,
            **{f"frz_vis__{s}": ufv[s] for s in ALL_SUBJECTS},
            **{f"frz_aud__{s}": ufa[s] for s in ALL_SUBJECTS},
            **{f"frz_joint__{s}": ufj[s] for s in ALL_SUBJECTS},
            **{f"lpft_vis__{s}": utv[s] for s in ALL_SUBJECTS},
            **{f"lpft_aud__{s}": uta[s] for s in ALL_SUBJECTS},
            **{f"lpft_joint__{s}": utj[s] for s in ALL_SUBJECTS},
        )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps({"elapsed_s": time.time() - t0, "cv_results": cv_results}, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
