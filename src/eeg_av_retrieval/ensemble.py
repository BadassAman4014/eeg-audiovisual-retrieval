"""Unified ensemble fusion and ranking interface for the 6-component Grand Ensemble."""
from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .ranking import csls_assignment_rankings, fuse_scores, rank_candidates, sinkhorn_rankings


class EEGRetrieverEnsemble:
    """Loads ensemble config, fuses component score matrices, and produces rankings."""

    def __init__(self, repo_dir: str | Path):
        self.root = Path(repo_dir).resolve()
        self.config = json.loads((self.root / "configs" / "ensemble.json").read_text(encoding="utf-8"))
        self.subjects: list[str] = self.config["subjects"]
        self.candidate_ids = np.asarray(self.config["candidate_ids"], dtype=np.int64)
        self.weights: dict[str, float] = self.config["fusion_weights"]

    def load_packaged_scores(self) -> dict[str, dict[str, NDArray[np.float64]]]:
        """Load the packaged component score matrices from scores/*.npz."""
        core = np.load(self.root / "scores" / "core_scores.npz", allow_pickle=False)
        upg = np.load(self.root / "scores" / "upgraded_scores.npz", allow_pickle=False)
        ubm = np.load(self.root / "scores" / "ubm_scores.npz", allow_pickle=False)

        def _find_matrix(arc: np.lib.npyio.NpzFile, preferred: str, fallback_token: str, sub: str) -> NDArray[np.float64]:
            key = f"{preferred}__{sub}"
            if key in arc:
                return np.asarray(arc[key], dtype=np.float64)
            matches = [k for k in arc.files if k.endswith(f"__{sub}") and fallback_token in k.split("__")[0]]
            if len(matches) == 1:
                return np.asarray(arc[matches[0]], dtype=np.float64)
            raise KeyError(f"Could not uniquely resolve {preferred} for {sub} (matches={matches})")

        out: dict[str, dict[str, NDArray[np.float64]]] = {k: {} for k in self.weights}
        out["fused"] = {}
        for s in self.subjects:
            out["temporal_multifamily"][s] = _find_matrix(core, "temporal_multifamily", "internal", s)
            out["audio_temporal_frozen"][s] = _find_matrix(core, "audio_temporal_frozen", "audio", s)
            out["visual_transformer_orig"][s] = _find_matrix(core, "visual_transformer_orig", "video", s)
            out["av_multiband_tf"][s] = np.asarray(upg[f"B_best__{s}"], dtype=np.float64)
            out["visual_transformer_band"][s] = np.asarray(upg[f"V_best__{s}"], dtype=np.float64)
            out["ubm_lpft_joint"][s] = np.asarray(ubm[f"lpft_joint__{s}"], dtype=np.float64)
            out["fused"][s] = fuse_scores(
                [out[name][s] for name in self.weights],
                [self.weights[name] for name in self.weights],
            )
        return out

    def fuse(
        self,
        component_scores: Mapping[str, Mapping[str, NDArray[np.floating]]],
        weights: Mapping[str, float] | None = None,
    ) -> dict[str, NDArray[np.float64]]:
        wmap = dict(weights) if weights is not None else self.weights
        names = list(wmap.keys())
        return {
            s: fuse_scores([component_scores[n][s] for n in names], [wmap[n] for n in names])
            for s in self.subjects
        }

    def rank(
        self,
        scores: Mapping[str, NDArray[np.floating]],
        *,
        method: str | None = None,
        tau: float | None = None,
        iters: int | None = None,
        csls_k: int = 1,
    ) -> dict[str, NDArray[np.int64]]:
        meth = method or self.config["ranking"]["default_method"]
        t = float(tau if tau is not None else self.config["ranking"]["tau"])
        n_it = int(iters if iters is not None else self.config["ranking"]["sinkhorn_iters"])
        if meth == "sinkhorn_argmax":
            return {s: sinkhorn_rankings(scores[s], self.candidate_ids, tau=t, iters=n_it, bijective=False) for s in self.subjects}
        if meth == "sinkhorn_hungarian":
            return {s: sinkhorn_rankings(scores[s], self.candidate_ids, tau=t, iters=n_it, bijective=True) for s in self.subjects}
        if meth == "csls_hungarian":
            return {s: csls_assignment_rankings(scores[s], self.candidate_ids, k=csls_k) for s in self.subjects}
        if meth == "independent":
            return {s: rank_candidates(scores[s], self.candidate_ids) for s in self.subjects}
        raise ValueError(f"Unknown ranking method: {meth}")
