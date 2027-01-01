"""Train the audio-only temporal Transformer branch (Whisper-small 145-dim, training-only norm)."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from eeg_av_retrieval.dsp import fft_bandpass_resample
from eeg_av_retrieval.io import load_test_subject, load_train_subject
from eeg_av_retrieval.models.dual_stream import AudioFrozenNet
from eeg_av_retrieval.ranking import fuse_scores

ROOT = Path(__file__).resolve().parents[1]


def _mp_infonce(z_eeg: torch.Tensor, z_stim: torch.Tensor, target: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    logits = logit_scale.exp().clamp(max=100.0) * (z_eeg @ z_stim.T)
    l_eeg = F.cross_entropy(logits, target)
    pos = F.one_hot(target, z_stim.shape[0]).float()
    l_stim = -(logits.log_softmax(0) * pos).sum(0) / pos.sum(0).clamp(min=1)
    return 0.5 * (l_eeg + l_stim[pos.sum(0) > 0].mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ensemble.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "audio_temporal_frozen")
    ap.add_argument("--out-scores", type=Path, default=ROOT / "scores" / "audio_temporal_frozen_scores.npz")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    aspec = cfg["branches"]["audio_temporal_frozen"]
    subjects = list(cfg["subjects"])
    cands = np.asarray(cfg["candidate_ids"], dtype=np.int64)
    seeds = list(aspec["seeds"])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_scores.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    af_raw = np.load(ROOT / cfg["features"]["audio_path"], allow_pickle=False)
    fit_mask = np.zeros(len(af_raw), dtype=bool)
    fit_mask[:1000] = True
    f_mu = af_raw[fit_mask].mean(axis=(0, 1), keepdims=True).astype(np.float32)
    f_sd = (af_raw[fit_mask].std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
    feats_all = torch.as_tensor((af_raw - f_mu) / f_sd, dtype=torch.float32, device=args.device)

    norm_save: dict[str, np.ndarray] = {"feature_mean": f_mu, "feature_std": f_sd}
    x_tr_list, slot_list, stim_list, test_norm = [], [], [], {}
    for si, s in enumerate(subjects):
        tr = load_train_subject(args.data_root, s)
        te = load_test_subject(args.data_root, s)
        e_tr = fft_bandpass_resample(tr.eeg, low_hz=0.2, high_hz=12.0, target_hz=50)
        e_te = fft_bandpass_resample(te.eeg, low_hz=0.2, high_hz=12.0, target_hz=50)
        mu = e_tr.mean(axis=0, keepdims=True)
        sd = e_tr.std(axis=(0, 2), keepdims=True) + 1e-8
        norm_save[f"eeg_mean_{s.replace('-', '')}"] = mu
        norm_save[f"eeg_scale_{s.replace('-', '')}"] = sd
        x_tr_list.append((e_tr - mu) / sd)
        slot_list.append(np.full(len(tr.video_ids), si, dtype=np.int64))
        stim_list.append(tr.video_ids - 1)
        test_norm[s] = torch.as_tensor((e_te - mu) / sd, dtype=torch.float32, device=args.device)

    np.savez(args.out_dir / "normalisation.npz", **norm_save)
    X = torch.as_tensor(np.concatenate(x_tr_list), dtype=torch.float32, device=args.device)
    S = torch.as_tensor(np.concatenate(slot_list), dtype=torch.long, device=args.device)
    stim_of = np.concatenate(stim_list)
    by_stim: dict[int, list[int]] = {}
    for idx, st in enumerate(stim_of.tolist()):
        by_stim.setdefault(st, []).append(idx)
    stims = np.array(sorted(by_stim))
    cand_feats = feats_all[torch.as_tensor(cands - 1, dtype=torch.long, device=args.device)]

    member_scores: dict[str, list[np.ndarray]] = {s: [] for s in subjects}
    for seed in seeds:
        torch.manual_seed(seed)
        gen = np.random.default_rng(seed)
        model = AudioFrozenNet(n_features=feats_all.shape[-1], n_slots=len(subjects)).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, fused=torch.device(args.device).type == "cuda")
        steps = math.ceil(len(stims) / args.batch)
        for _ in range(args.epochs):
            model.train()
            order = gen.permutation(stims)
            for b in range(steps):
                batch_st = order[b * args.batch:(b + 1) * args.batch]
                rows = torch.as_tensor(np.concatenate([by_stim[st] for st in batch_st]), device=args.device)
                local = {st: j for j, st in enumerate(batch_st.tolist())}
                target = torch.as_tensor([local[st] for st in stim_of[rows.cpu().numpy()].tolist()], device=args.device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z_stim = model.encode_stimulus(feats_all[torch.as_tensor(batch_st, device=args.device)])
                    z_eeg = model.encode_eeg(X[rows], S[rows])
                loss = _mp_infonce(z_eeg.float(), z_stim.float(), target, model.logit_scale)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        torch.save(model.state_dict(), args.out_dir / f"seed{seed}.pt")
        for si, s in enumerate(subjects):
            sq = torch.full((len(test_norm[s]),), si, dtype=torch.long, device=args.device)
            member_scores[s].append(model.score(test_norm[s], sq, cand_feats).double().cpu().numpy())
        print(f"  seed {seed} done", flush=True)

    (args.out_dir / "config.json").write_text(
        json.dumps({
            "seeds": seeds,
            "architecture": {
                "N_FEATURES": int(feats_all.shape[-1]),
                "N_SLOTS": len(subjects),
                "HIDDEN": 128,
                "LATENT": 32,
                "KERNEL": 5,
                "DILATIONS": [1, 2, 4, 8],
                "EEG_KERNEL": 9,
                "TF_DIM": 64,
                "TF_LAYERS": 2,
                "TF_HEADS": 4,
                "TF_DROPOUT": 0.1,
                "DROPOUT": 0.5,
                "INPUT_DROPOUT": 0.5,
                "GROUP_NORM_GROUPS": 8,
            },
            "our_subject_slots": {str(i + 1): i for i in range(len(subjects))},
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savez(args.out_scores, **{f"audio_temporal_frozen__{s}": fuse_scores(member_scores[s]) for s in subjects})
    print(f"Done in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
