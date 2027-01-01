"""Train the 4-band EEG + Transformer residual dual-stream branch (av_multiband_tf, 12 seeds)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eeg_av_retrieval.dsp import prepare_band_stack
from eeg_av_retrieval.io import load_test_subject, load_train_subject
from eeg_av_retrieval.models.dual_stream import MultibandDualConfig, MultibandDualEncoder
from eeg_av_retrieval.ranking import fuse_scores
from eeg_av_retrieval.stimulus import apply_stimulus_transform, fit_stimulus_transform, save_transform

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ensemble.json")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "weights" / "av_multiband_tf")
    ap.add_argument("--out-scores", type=Path, default=ROOT / "scores" / "av_multiband_tf_scores.npz")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    bspec = cfg["branches"]["av_multiband_tf"]
    subjects = list(cfg["subjects"])
    cands = np.asarray(cfg["candidate_ids"], dtype=np.int64)
    bands = tuple(tuple(b) for b in bspec["bands"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_scores.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    audio_raw = np.load(ROOT / cfg["features"]["audio_path"], allow_pickle=False)
    clip_raw = np.load(ROOT / cfg["features"]["clip_path"], allow_pickle=False)
    transform = fit_stimulus_transform(
        audio_raw, clip_raw, np.arange(1, 1001, dtype=np.int64), clip_pca_k=int(bspec["params"]["clip_pca_k"]),
    )
    save_transform(transform, args.out_dir / "stimulus_transform.npz")
    stim_feats = apply_stimulus_transform(audio_raw, clip_raw, transform)

    train_eeg, train_ids, test_eeg = {}, {}, {}
    for s in subjects:
        tr = load_train_subject(args.data_root, s)
        te = load_test_subject(args.data_root, s)
        train_eeg[s] = prepare_band_stack(tr.eeg, bands, normalize=True)
        train_ids[s] = tr.video_ids
        test_eeg[s] = prepare_band_stack(te.eeg, bands, normalize=True)

    member_scores: dict[str, list[np.ndarray]] = {s: [] for s in subjects}
    temps = []
    for seed in bspec["seeds"]:
        mc = MultibandDualConfig(**bspec["params"], seed=int(seed))
        enc = MultibandDualEncoder(stim_feats.shape[-1], subjects, mc, device=args.device)
        temp = enc.fit(stim_feats, train_eeg, train_ids)
        temps.append(temp)
        enc.save_safetensors(args.out_dir / f"seed{seed}.safetensors")
        for s in subjects:
            member_scores[s].append(enc.score(stim_feats, test_eeg[s], s, cands))
        print(f"  seed {seed} done (temp={temp:.2f})", flush=True)

    (args.out_dir / "config.json").write_text(json.dumps(bspec, indent=2) + "\n", encoding="utf-8")
    np.savez(args.out_scores, **{f"B_best__{s}": fuse_scores(member_scores[s]) for s in subjects})
    print(f"Done in {time.time() - t0:.1f}s (mean_temp={np.mean(temps):.2f})", flush=True)


if __name__ == "__main__":
    main()
