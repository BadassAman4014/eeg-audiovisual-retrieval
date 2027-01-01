"""Run inference using staged checkpoints (weights/) and/or packaged scores -> submission ZIP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eeg_av_retrieval.dsp import apply_whitening, fft_bandpass_resample, prepare_band_stack, prepare_eeg_50hz, prepare_visual_eeg
from eeg_av_retrieval.ensemble import EEGRetrieverEnsemble
from eeg_av_retrieval.io import BLIND_SUBJECTS, load_test_subject
from eeg_av_retrieval.models.dual_stream import AudioFrozenNet, MultibandDualEncoder
from eeg_av_retrieval.models.visual_tf import VisualEEGTransformer, VisualTransformerConfig
from eeg_av_retrieval.ranking import fuse_scores, write_submission_zip
from eeg_av_retrieval.stimulus import apply_stimulus_transform, load_transform

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "infer")
    ap.add_argument("--method", choices=("sinkhorn_argmax", "sinkhorn_hungarian", "csls_hungarian", "independent"),
                    default="sinkhorn_argmax")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    ens = EEGRetrieverEnsemble(ROOT)
    cfg = ens.config
    subjects = ens.subjects
    cands = ens.candidate_ids
    test_raw = {s: load_test_subject(args.data_root, s).eeg for s in subjects}

    # Start from packaged score matrices so components without local raw checkpoints can still fuse cleanly
    component_scores = ens.load_packaged_scores()
    component_scores.pop("fused", None)

    audio_raw = np.load(ROOT / cfg["features"]["audio_path"], allow_pickle=False)
    clip_raw = np.load(ROOT / cfg["features"]["clip_path"], allow_pickle=False)

    # 1. Recompute av_multiband_tf from safetensors checkpoints if present
    mb_dir = ROOT / "weights" / "av_multiband_tf"
    if (mb_dir / "stimulus_transform.npz").exists():
        bspec = cfg["branches"]["av_multiband_tf"]
        feats = apply_stimulus_transform(audio_raw, clip_raw, load_transform(mb_dir / "stimulus_transform.npz"))
        bands = tuple(tuple(b) for b in bspec["bands"])
        models = [MultibandDualEncoder.load_safetensors(mb_dir / f"seed{sd}.safetensors", device=args.device) for sd in bspec["seeds"]]
        component_scores["av_multiband_tf"] = {
            s: fuse_scores([m.score(feats, prepare_band_stack(test_raw[s], bands), s, cands) for m in models])
            for s in subjects
        }

    # 2. Recompute audio_temporal_frozen from .pt checkpoints if present
    af_dir = ROOT / "weights" / "audio_temporal_frozen"
    if (af_dir / "normalisation.npz").exists() and (af_dir / "config.json").exists():
        aconf = json.loads((af_dir / "config.json").read_text(encoding="utf-8"))
        norm = np.load(af_dir / "normalisation.npz", allow_pickle=False)
        mu, sd = norm["feature_mean"], norm["feature_std"]
        feats_t = torch.as_tensor((audio_raw[cands - 1] - mu) / sd, dtype=torch.float32, device=args.device)
        arch = aconf["architecture"]
        slot_map = {int(k): int(v) for k, v in aconf["our_subject_slots"].items()}
        models = []
        for seed in aconf["seeds"]:
            m = AudioFrozenNet(
                n_features=arch["N_FEATURES"], n_slots=arch["N_SLOTS"], hidden=arch["HIDDEN"],
                latent=arch["LATENT"], kernel=arch["KERNEL"], dilations=tuple(arch["DILATIONS"]),
                eeg_kernel=arch["EEG_KERNEL"], tf_dim=arch["TF_DIM"], tf_layers=arch["TF_LAYERS"],
                tf_heads=arch["TF_HEADS"], tf_dropout=arch["TF_DROPOUT"], dropout=arch["DROPOUT"],
                in_dropout=arch["INPUT_DROPOUT"], group_norm_groups=arch["GROUP_NORM_GROUPS"],
            ).to(args.device)
            m.load_state_dict(torch.load(af_dir / f"seed{seed}.pt", map_location=args.device, weights_only=True))
            models.append(m.eval())
        out_af = {}
        for s in subjects:
            num = int(s.split("-")[1])
            eeg = fft_bandpass_resample(test_raw[s], low_hz=0.2, high_hz=12.0, target_hz=50)
            xm = torch.as_tensor((eeg - norm[f"eeg_mean_sub{num:02d}"]) / norm[f"eeg_scale_sub{num:02d}"], dtype=torch.float32, device=args.device)
            sq = torch.full((len(xm),), slot_map[num], dtype=torch.long, device=args.device)
            out_af[s] = fuse_scores([m.score(xm, sq, feats_t).double().cpu().numpy() for m in models])
        component_scores["audio_temporal_frozen"] = out_af

    # 3. Recompute visual_transformer_orig from .pt checkpoints if present
    vo_dir = ROOT / "weights" / "visual_transformer_orig"
    if (vo_dir / "normalisation.npz").exists() and (vo_dir / "config.json").exists():
        vconf = json.loads((vo_dir / "config.json").read_text(encoding="utf-8"))
        vnorm = np.load(vo_dir / "normalisation.npz", allow_pickle=False)
        vc = VisualTransformerConfig(
            n_channels=vconf["architecture"]["N_CHANNELS"], n_samples=vconf["architecture"]["N_SAMPLES"],
            patch=vconf["architecture"]["PATCH"], d_model=vconf["architecture"]["D_MODEL"],
            depth=vconf["architecture"]["DEPTH"], heads=vconf["architecture"]["HEADS"],
            dropout=vconf["architecture"]["DROPOUT"], n_slots=vconf["architecture"]["N_SLOTS"],
            band_low_hz=None, band_high_hz=None,
        )
        models = []
        for seed in vconf["seeds"]:
            m = VisualEEGTransformer(vc, device=args.device)
            m.load_pt(vo_dir / f"seed{seed}.pt")
            models.append(m)
        out_vo = {}
        for idx, s in enumerate(subjects):
            num = int(s.split("-")[1])
            x100 = prepare_visual_eeg(test_raw[s], band=None)
            xn = apply_whitening(x100, vnorm[f"whitening_sub{num:02d}"], vnorm[f"mean_sub{num:02d}"], vnorm[f"std_sub{num:02d}"], n_samples=vc.n_samples)
            out_vo[s] = fuse_scores([m.score(xn, 10 + idx, clip_raw, cands) for m in models])
        component_scores["visual_transformer_orig"] = out_vo

    fused = ens.fuse(component_scores)
    rankings = ens.rank(fused, method=args.method, tau=args.tau)
    args.output.mkdir(parents=True, exist_ok=True)
    meta = write_submission_zip(rankings, args.output, cands, BLIND_SUBJECTS, zip_name=f"submission_{args.method}.zip")
    print(f"Saved {args.output / meta['zip_name']} (sha256={meta['zip_sha256'][:12]}...)")


if __name__ == "__main__":
    main()
