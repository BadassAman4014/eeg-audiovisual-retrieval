"""Unit tests for score normalization, fusion, CSLS, Hungarian, log-Sinkhorn OT, and ZIP export."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pytest

from eeg_av_retrieval.ranking import (
    csls_assignment_rankings,
    csls_scores,
    fuse_scores,
    hungarian_rankings,
    log_sinkhorn,
    rank_candidates,
    retrieval_metrics,
    row_zscore,
    sinkhorn_rankings,
    write_submission_zip,
)


def test_row_zscore_zero_mean_unit_std():
    x = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
    z = row_zscore(x)
    assert np.allclose(z.mean(axis=1), 0.0, atol=1e-7)
    assert np.allclose(z.std(axis=1), 1.0, atol=1e-6)


def test_log_sinkhorn_doubly_stochastic():
    rng = np.random.default_rng(0)
    s = rng.normal(size=(10, 10))
    p = np.exp(log_sinkhorn(s, tau=0.25, iters=60))
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6)
    assert np.allclose(p.sum(axis=0), 1.0, atol=1e-6)


def test_hungarian_and_csls_bijective_top1():
    rng = np.random.default_rng(42)
    ids = np.arange(1001, 1013, dtype=np.int64)
    s = rng.normal(size=(12, 12))
    rk_h = hungarian_rankings(s, ids)
    rk_c = csls_assignment_rankings(s, ids, k=1)
    assert len(np.unique(rk_h[:, 0])) == 12
    assert len(np.unique(rk_c[:, 0])) == 12
    assert np.all(np.sort(rk_h, axis=1) == ids[None, :])
    assert np.all(np.sort(rk_c, axis=1) == ids[None, :])


def test_sinkhorn_rankings_and_metrics():
    ids = np.arange(1001, 1009, dtype=np.int64)
    s = np.eye(8) * 5.0
    rk = sinkhorn_rankings(s, ids, tau=0.25, iters=40, bijective=False)
    m = retrieval_metrics(rk, ids)
    assert m["top1"] == 1.0
    assert m["mrr"] == 1.0


def test_fuse_scores_validates_weights():
    a = np.eye(4)
    with pytest.raises(ValueError):
        fuse_scores([a, a], weights=[1.0])
    with pytest.raises(ValueError):
        fuse_scores([a, a], weights=[0.0, 0.0])


def test_write_submission_zip_deterministic(tmp_path: Path):
    ids = np.arange(1001, 1006, dtype=np.int64)
    rk = {"sub-05": rank_candidates(np.eye(5), ids), "sub-06": rank_candidates(np.eye(5), ids)}
    m1 = write_submission_zip(rk, tmp_path / "a", ids, ("sub-05", "sub-06"), zip_name="sub.zip")
    m2 = write_submission_zip(rk, tmp_path / "b", ids, ("sub-05", "sub-06"), zip_name="sub.zip")
    assert m1["zip_sha256"] == m2["zip_sha256"]
    with zipfile.ZipFile(tmp_path / "a" / "sub.zip") as zf:
        assert zf.namelist() == ["sub-05_ranked_candidate_list.npy", "sub-06_ranked_candidate_list.npy"]
        assert all(info.create_system == 0 for info in zf.infolist())


def test_csls_scores_validates_k():
    with pytest.raises(ValueError):
        csls_scores(np.eye(4), k=0)
    with pytest.raises(ValueError):
        csls_scores(np.eye(4), k=5)
