"""Row z-scoring, score fusion, CSLS, deterministic Hungarian, log-Sinkhorn OT, metrics, and ZIP export."""
from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar


def row_zscore(scores: NDArray[np.floating]) -> NDArray[np.float64]:
    s = np.asarray(scores, dtype=np.float64)
    s = s - s.mean(axis=1, keepdims=True)
    return s / (s.std(axis=1, keepdims=True) + 1e-9)


def fuse_scores(
    matrices: Sequence[NDArray[np.floating]],
    weights: Sequence[float] | None = None,
) -> NDArray[np.float64]:
    w = list(weights) if weights is not None else [1.0] * len(matrices)
    if len(w) != len(matrices) or sum(w) == 0.0:
        raise ValueError("weights must match matrices and have non-zero sum")
    return sum(wi * row_zscore(mi) for wi, mi in zip(w, matrices)) / sum(w)


def rank_candidates(scores: NDArray[np.floating], candidate_ids: NDArray[np.integer]) -> NDArray[np.int64]:
    order = np.argsort(-np.asarray(scores, dtype=np.float64), axis=1, kind="stable")
    return np.asarray(candidate_ids, dtype=np.int64)[order]


def csls_scores(scores: NDArray[np.floating], k: int = 1) -> NDArray[np.float64]:
    """Deterministic cross-domain similarity local scaling (CSLS)."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("CSLS requires a finite nonempty 2-D score matrix")
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer neighbor count")
    if k < 1 or k > min(values.shape):
        raise ValueError("k must be between 1 and the smaller matrix dimension")
    row_nb = np.partition(values, values.shape[1] - k, axis=1)[:, -k:].mean(axis=1)
    col_nb = np.partition(values, values.shape[0] - k, axis=0)[-k:, :].mean(axis=0)
    return 2.0 * values - row_nb[:, None] - col_nb[None, :]


def maximum_weight_assignment(scores: NDArray[np.floating]) -> NDArray[np.int64]:
    """Deterministic O(n^3) Hungarian algorithm for 1-to-1 maximum-weight assignment."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Assignment requires a finite nonempty square matrix")
    cost = -values
    n = len(cost)
    u = np.zeros(n + 1)
    v = np.zeros(n + 1)
    matched_row = np.zeros(n + 1, dtype=np.int64)
    predecessor = np.zeros(n + 1, dtype=np.int64)
    for row in range(1, n + 1):
        matched_row[0] = row
        column = 0
        minimum = np.full(n + 1, np.inf)
        visited = np.zeros(n + 1, dtype=bool)
        while True:
            visited[column] = True
            current_row = matched_row[column]
            delta = np.inf
            next_column = 0
            for candidate in range(1, n + 1):
                if not visited[candidate]:
                    reduced = cost[current_row - 1, candidate - 1] - u[current_row] - v[candidate]
                    if reduced < minimum[candidate]:
                        minimum[candidate] = reduced
                        predecessor[candidate] = column
                    if minimum[candidate] < delta:
                        delta = minimum[candidate]
                        next_column = candidate
            for candidate in range(n + 1):
                if visited[candidate]:
                    u[matched_row[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matched_row[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matched_row[column] = matched_row[previous]
            column = previous
            if column == 0:
                break
    result = np.empty(n, dtype=np.int64)
    for column in range(1, n + 1):
        result[matched_row[column] - 1] = column - 1
    return result


def hungarian_rankings(scores: NDArray[np.floating], candidate_ids: NDArray[np.integer]) -> NDArray[np.int64]:
    """Promote the globally assigned ID to rank 1; keep remaining ranks in stable score order."""
    assigned = maximum_weight_assignment(scores)
    ids = np.asarray(candidate_ids)
    if ids.ndim != 1 or len(ids) != len(assigned) or len(np.unique(ids)) != len(ids):
        raise ValueError("candidate_ids must contain one unique integer ID per column")
    ids = ids.astype(np.int64, copy=False)
    ordinary = np.argsort(-np.asarray(scores, dtype=np.float64), axis=1, kind="stable")
    out = np.empty_like(ordinary, dtype=np.int64)
    for i, (cols, pick) in enumerate(zip(ordinary, assigned)):
        out[i, 0] = ids[pick]
        out[i, 1:] = ids[cols[cols != pick]]
    return out


def csls_assignment_rankings(
    scores: NDArray[np.floating],
    candidate_ids: NDArray[np.integer],
    k: int = 1,
) -> NDArray[np.int64]:
    """Build full CSLS rankings with a unique Hungarian rank-1 assignment."""
    return hungarian_rankings(csls_scores(scores, k=k), candidate_ids)


def log_softmax(x: NDArray[np.floating], axis: int) -> NDArray[np.float64]:
    arr = np.asarray(x, dtype=np.float64)
    peak = arr.max(axis=axis, keepdims=True)
    return arr - (peak + np.log(np.exp(arr - peak).sum(axis=axis, keepdims=True)))


def log_sinkhorn(scores: NDArray[np.floating], tau: float = 0.25, iters: int = 60) -> NDArray[np.float64]:
    """Entropy-regularized log-domain Sinkhorn-Knopp optimal transport scaling."""
    mat = np.asarray(scores, dtype=np.float64)
    if mat.ndim != 2 or mat.size == 0 or not np.isfinite(mat).all():
        raise ValueError("log_sinkhorn requires a finite non-empty 2-D matrix")
    if tau <= 0.0 or iters < 1:
        raise ValueError("tau must be positive and iters >= 1")
    x = mat / float(tau)
    for _ in range(iters):
        x = log_softmax(x, axis=1)
        x = log_softmax(x, axis=0)
    return x


def sinkhorn_rankings(
    scores: NDArray[np.floating],
    candidate_ids: NDArray[np.integer],
    *,
    tau: float = 0.25,
    iters: int = 60,
    bijective: bool = False,
) -> NDArray[np.int64]:
    lp = log_sinkhorn(scores, tau=tau, iters=iters)
    return hungarian_rankings(lp, candidate_ids) if bijective else rank_candidates(lp, candidate_ids)


def fit_temperature_nll(
    matrices: Sequence[NDArray[np.floating]],
    labels: Sequence[NDArray[np.integer]],
    candidates: Sequence[NDArray[np.integer]],
    *,
    sinkhorn: bool = True,
    iters: int = 30,
) -> float:
    """Fit temperature tau minimizing mean row-wise cross-entropy NLL."""
    pairs = [
        (np.asarray(m, dtype=np.float64), np.searchsorted(c, y))
        for m, y, c in zip(matrices, labels, candidates)
    ]

    def objective(log_tau: float) -> float:
        tau = float(np.exp(log_tau))
        nll, count = 0.0, 0
        for m, idx in pairs:
            lp = log_sinkhorn(m, tau=tau, iters=iters) if sinkhorn else log_softmax(m / tau, axis=1)
            nll -= float(lp[np.arange(len(idx)), idx].sum())
            count += len(idx)
        return nll / max(count, 1)

    res = minimize_scalar(objective, bounds=(np.log(0.05), np.log(3.0)), method="bounded", options={"xatol": 0.02})
    return float(np.exp(res.x))


def retrieval_metrics(rankings: NDArray[np.integer], labels: NDArray[np.integer]) -> dict[str, int | float]:
    ranked = np.asarray(rankings)
    truth = np.asarray(labels)
    if ranked.ndim != 2 or truth.ndim != 1 or len(ranked) != len(truth):
        raise ValueError("Incompatible ranking and label shapes")
    hits = ranked == truth[:, None]
    if not np.all(hits.sum(axis=1) == 1):
        raise ValueError("Each true label must appear exactly once per row")
    ranks = np.argmax(hits, axis=1) + 1
    top1 = int(np.sum(ranks <= 1))
    top5 = int(np.sum(ranks <= min(5, ranked.shape[1])))
    return {
        "queries": int(len(ranks)),
        "top1_hits": top1,
        "top1": float(top1 / len(ranks)),
        "top5_hits": top5,
        "top5": float(top5 / len(ranks)),
        "mrr": float(np.mean(1.0 / ranks)),
        "mean_rank": float(np.mean(ranks)),
    }


def write_submission_zip(
    rankings: Mapping[str, NDArray[np.integer]],
    output_dir: str | Path,
    candidate_ids: NDArray[np.integer],
    subjects: Sequence[str],
    *,
    zip_name: str = "submission.zip",
    save_arrays: bool = True,
) -> dict[str, object]:
    """Export validated NPY ranking matrices and a cross-platform deterministic ZIP."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = np.asarray(candidate_ids, dtype=np.int64)
    expected_sorted = np.sort(ids)[None, :]
    hashes: dict[str, str] = {}
    payloads: dict[str, bytes] = {}
    members: list[str] = []
    for sub in subjects:
        arr = np.asarray(rankings[sub], dtype=np.int64)
        if arr.shape != (len(ids), len(ids)):
            raise ValueError(f"{sub} ranking shape {arr.shape} != {(len(ids), len(ids))}")
        if not np.all(np.sort(arr, axis=1) == expected_sorted):
            raise ValueError(f"{sub} rows are not valid permutations")
        name = f"{sub}_ranked_candidate_list.npy"
        if save_arrays:
            path = out_dir / name
            np.save(path, arr, allow_pickle=False)
            raw = path.read_bytes()
        else:
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            raw = buf.getvalue()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        payloads[name] = raw
        members.append(name)

    zip_path = out_dir / zip_name
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name in members:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 0
            info.create_version = 20
            info.external_attr = 0o600 << 16
            zf.writestr(info, payloads[name])
    return {
        "zip_name": zip_name,
        "members": members,
        "sha256": hashes,
        "zip_sha256": hashlib.sha256(zip_path.read_bytes()).hexdigest(),
    }
