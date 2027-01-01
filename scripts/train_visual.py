"""Fine-tune the THINGS-EEG2 pretrained visual EEG transformer (orig or 0.2-12 Hz bandpass variant)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from eeg_av_retrieval.dsp import apply_whitening, fit_whitening, prepare_visual_eeg
from eeg_av_retrieval.io import load_test_subject, load_train_subject
from eeg_av_retrieval.models.visual_tf import VisualEEGTransformer, VisualTransformerConfig
from eeg_av_retrieval.ranking import fuse_scores

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--variant", choices=("orig", "band"), default="band",
                    help="'orig' = no bandpass (visual_transformer_orig); 'band' = 0.2-12 Hz (V5)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "ensemble.json")
    ap.add_argument("--pretrained-dir", type=Path, default=ROOT / "weights" / "pretrained_things")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-scores", type=Path, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    branch_key = "visual_transformer_orig" if args.variant == "orig" else "visual_transformer_band"
    vspec = cfg["branches"][branch_key]
    band = None if vspec["band"] is None else tuple(vspec["band"])
    n_samples = int(vspec["n_samples"])
    subjects = list(cfg["subjects"])
    cands = np.asarray(cfg["candidate_ids"], dtype=np.int64)

    out_dir = args.out_dir or (ROOT / "weights" / branch_key)
    out_scores = args.out_scores or (ROOT / "scores" / f"{branch_key}_scores.npz")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_scores.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    clip_raw = np.load(ROOT / cfg["features"]["clip_path"], allow_pickle=False)
    train_norm, train_ids, test_norm = {}, {}, {}
    norm_save: dict[str, np.ndarray] = {}
    for s in subjects:
        tr = load_train_subject(args.data_root, s)
        te = load_test_subject(args.data_root, s)
        x_tr100 = prepare_visual_eeg(tr.eeg, band=band)
        x_te100 = prepare_visual_eeg(te.eeg, band=band)
        W, mu, sd = fit_whitening(x_tr100, n_samples=n_samples)
        train_norm[s] = apply_whitening(x_tr100, W, mu, sd, n_samples=n_samples)
        test_norm[s] = apply_whitening(x_te100, W, mu, sd, n_samples=n_samples)
        train_ids[s] = tr.video_ids
        norm_save[f"whitening_{s}"] = W
        norm_save[f"mean_{s}"] = mu
        norm_save[f"std_{s}"] = sd
    np.savez(out_dir / "normalisation.npz", **norm_save)

    member_scores: dict[str, list[np.ndarray]] = {s: [] for s in subjects}
    history = []
    for seed in vspec["seeds"]:
        vc = VisualTransformerConfig(**vspec["params"], seed=int(seed))
        model = VisualEEGTransformer(vc, device=args.device)
        model.init_pretrained(args.pretrained_dir / f"seed{seed}.pt")
        info = model.fit(train_norm, train_ids, subjects, clip_raw)
        model.save_safetensors(out_dir / f"seed{seed}.safetensors")
        history.append({"seed": int(seed), **info})
        for idx, s in enumerate(subjects):
            member_scores[s].append(model.score(test_norm[s], 10 + idx, clip_raw, cands))
        print(f"  [{args.variant}] seed {seed} best_epoch={info['best_epoch']} score={info['best_score']:.2f}", flush=True)

    np.savez(out_scores, **{f"{'V_best' if args.variant == 'band' else branch_key}__{s}": fuse_scores(member_scores[s]) for s in subjects})
    (out_dir / "training_meta.json").write_text(json.dumps({"variant": args.variant, "history": history}, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {time.time() - t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
