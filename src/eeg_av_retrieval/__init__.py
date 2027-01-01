"""EEG-to-Audiovisual Retrieval ensemble library."""
from .ensemble import EEGRetrieverEnsemble
from .ranking import (
    csls_assignment_rankings,
    csls_scores,
    fit_temperature_nll,
    fuse_scores,
    hungarian_rankings,
    log_sinkhorn,
    rank_candidates,
    retrieval_metrics,
    row_zscore,
    sinkhorn_rankings,
    write_submission_zip,
)

__version__ = "1.0.0"

__all__ = [
    "EEGRetrieverEnsemble",
    "__version__",
    "csls_assignment_rankings",
    "csls_scores",
    "fit_temperature_nll",
    "fuse_scores",
    "hungarian_rankings",
    "log_sinkhorn",
    "rank_candidates",
    "retrieval_metrics",
    "row_zscore",
    "sinkhorn_rankings",
    "write_submission_zip",
]
