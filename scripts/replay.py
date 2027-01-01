"""Deterministic zero-GPU replay from packaged score matrices -> submission ZIP archives."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from eeg_av_retrieval.ensemble import EEGRetrieverEnsemble
from eeg_av_retrieval.io import BLIND_SUBJECTS
from eeg_av_retrieval.ranking import write_submission_zip

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-dir", type=Path, default=ROOT)
    ap.add_argument("--output", type=Path, default=ROOT / "outputs" / "replay")
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=60)
    args = ap.parse_args()

    ens = EEGRetrieverEnsemble(args.repo_dir)
    scores = ens.load_packaged_scores()
    fused = scores["fused"]

    rk_sink_arg = ens.rank(fused, method="sinkhorn_argmax", tau=args.tau, iters=args.iters)
    rk_csls_h = ens.rank(fused, method="csls_hungarian", csls_k=1)

    args.output.mkdir(parents=True, exist_ok=True)
    meta_arg = write_submission_zip(
        rk_sink_arg, args.output, ens.candidate_ids, BLIND_SUBJECTS, zip_name="submission_sinkhorn_argmax.zip",
    )
    meta_csls = write_submission_zip(
        rk_csls_h, args.output, ens.candidate_ids, BLIND_SUBJECTS, zip_name="submission_csls1_hungarian.zip",
    )
    run_meta = {
        "tau": args.tau,
        "sinkhorn_iters": args.iters,
        "weights": ens.weights,
        "submission_sinkhorn_argmax": meta_arg,
        "submission_csls1_hungarian": meta_csls,
    }
    (args.output / "run.json").write_text(json.dumps(run_meta, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote deterministic submission ZIPs to {args.output}")


if __name__ == "__main__":
    main()
