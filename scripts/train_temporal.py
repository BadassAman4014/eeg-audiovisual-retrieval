"""Train the 5-family causal temporal dual encoder (60 checkpoints = 5 families x 12 seeds)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from eeg_av_retrieval.dsp import prepare_eeg_50hz
from eeg_av_retrieval.io import ALL_SUBJECTS, CANDIDATE_IDS, load_test_subject, load_train_subject
from eeg_av_retrieval.models.dual_stream import TemporalDualConfig, TemporalDualEncoder
from eeg_av_retrieval.ranking import fuse_scores
from eeg_av_retrieval.stimulus import build_multifamily_features

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="Dataset root containing trn/, tst/, stimuli_*/")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "features" / "multifamily_cache")
    ap.add_argument("--out-weights", type=Path, default=ROOT / "weights" / "temporal_multifamily")
    ap.add_argument("--out-scores", type=Path, default=ROOT / "scores" / "temporal_multifamily_scores.npz")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ensemble.json")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    fam_cfg = cfg["branches"]["temporal_multifamily"]
    band = tuple(fam_cfg["band"])
    subjects = tuple(cfg["subjects"])
    cands = np.asarray(cfg["candidate_ids"], dtype=np.int64)

    args.out_weights.mkdir(parents=True, exist_ok=True)
    args.out_scores.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_eeg, train_ids, test_eeg = {}, {}, {}
    for s in subjects:
        tr = load_train_subject(args.data_root, s)
        te = load_test_subject(args.data_root, s)
        train_eeg[s] = prepare_eeg_50hz(tr.eeg, band=band)
        train_ids[s] = tr.video_ids
        test_eeg[s] = prepare_eeg_50hz(te.eeg, band=band)

    all_family_scores: dict[str, list[np.ndarray]] = {s: [] for s in subjects}
    for fam in fam_cfg["families"]:
        name = fam["name"]
        print(f"=== Family {name} ({len(fam['seeds'])} seeds) ===", flush=True)
        feats = build_multifamily_features(args.data_root, args.cache_dir, fam["features"], device=args.device)
        fam_scores: dict[str, list[np.ndarray]] = {s: [] for s in subjects}
        for seed in fam["seeds"]:
            dc = TemporalDualConfig(**fam["config"], seed=int(seed))
            model = TemporalDualEncoder(feats, subjects, dc, device=args.device)
            model.fit(train_eeg, train_ids, log=print)
            ckpt = args.out_weights / f"{name}-seed{seed}.pt"
            torch.save(model.state_dict(), ckpt)
            for s in subjects:
                fam_scores[s].append(model.score(test_eeg[s], s, cands))
        for s in subjects:
            all_family_scores[s].append(fuse_scores(fam_scores[s]))

    fused = {f"temporal_multifamily__{s}": fuse_scores(all_family_scores[s]) for s in subjects}
    np.savez(args.out_scores, **fused)
    print(f"Done in {time.time() - t0:.1f}s -> {args.out_weights} & {args.out_scores}", flush=True)


if __name__ == "__main__":
    main()
