"""Evaluate all 6 ensemble components and the fused Grand Ensemble on DEV (sub-01..04)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eeg_av_retrieval.ensemble import EEGRetrieverEnsemble
from eeg_av_retrieval.io import EVAL_SUBJECTS, load_eval_labels
from eeg_av_retrieval.ranking import retrieval_metrics

ROOT = Path(__file__).resolve().parents[1]


def _pool_metrics(rankings: dict[str, np.ndarray], labels: dict[str, np.ndarray], subjects: tuple[str, ...]) -> dict:
    per_sub = {s: retrieval_metrics(rankings[s], labels[s]) for s in subjects}
    q = sum(m["queries"] for m in per_sub.values())
    t1 = sum(m["top1_hits"] for m in per_sub.values())
    t5 = sum(m["top5_hits"] for m in per_sub.values())
    mrr = float(np.mean([m["mrr"] for m in per_sub.values()]))
    mr = float(np.mean([m["mean_rank"] for m in per_sub.values()]))
    return {
        "pooled": {
            "queries": int(q),
            "top1_hits": int(t1),
            "top1": float(t1 / q),
            "top5_hits": int(t5),
            "top5": float(t5 / q),
            "mrr": mrr,
            "mean_rank": mr,
        },
        "per_subject": per_sub,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="Dataset root containing tst_stim/")
    ap.add_argument("--repo-dir", type=Path, default=ROOT)
    ap.add_argument("--tau", type=float, default=0.25)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "dev_eval.json")
    args = ap.parse_args()

    ens = EEGRetrieverEnsemble(args.repo_dir)
    scores = ens.load_packaged_scores()
    labels = load_eval_labels(args.data_root, EVAL_SUBJECTS)

    report: dict[str, dict] = {}
    for name in list(ens.weights.keys()) + ["fused"]:
        report[name] = {}
        for meth in ("independent", "csls_hungarian", "sinkhorn_argmax", "sinkhorn_hungarian"):
            rk = ens.rank(scores[name], method=meth, tau=args.tau, iters=args.iters)
            report[name][meth] = _pool_metrics(rk, labels, EVAL_SUBJECTS)
        p_ind = report[name]["independent"]["pooled"]
        p_csl = report[name]["csls_hungarian"]["pooled"]
        p_sk = report[name]["sinkhorn_argmax"]["pooled"]
        print(
            f"{name:26s} | Ind {p_ind['top1']*100:5.2f}/{p_ind['top5']*100:5.2f}/{p_ind['mrr']:.4f}"
            f" | CSLS1+H {p_csl['top1']*100:5.2f}/{p_csl['top5']*100:5.2f}/{p_csl['mrr']:.4f}"
            f" | Sink({args.tau:.2f}) {p_sk['top1']*100:5.2f}/{p_sk['top5']*100:5.2f}/{p_sk['mrr']:.4f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
