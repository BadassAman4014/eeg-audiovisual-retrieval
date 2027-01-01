"""Unit tests for EEG filtering, multi-band decomposition, and whitening."""
from __future__ import annotations

import numpy as np

from eeg_av_retrieval.dsp import (
    apply_whitening,
    fit_whitening,
    normalize_split,
    prepare_band_stack,
    prepare_eeg_50hz,
    prepare_visual_eeg,
    zero_phase_bandpass,
)


def test_zero_phase_bandpass_shape_and_finite():
    rng = np.random.default_rng(0)
    eeg = rng.normal(size=(8, 17, 1500)).astype(np.float32)
    out = zero_phase_bandpass(eeg, sample_rate_hz=500.0, low_hz=0.2, high_hz=12.0)
    assert out.shape == eeg.shape
    assert np.isfinite(out).all()


def test_prepare_eeg_50hz_and_multiband():
    rng = np.random.default_rng(1)
    eeg = rng.normal(size=(6, 17, 1500)).astype(np.float32)
    x50 = prepare_eeg_50hz(eeg, band=(0.2, 12.0))
    assert x50.shape == (6, 150, 17)
    bands = ((0.2, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 22.0))
    xm = prepare_band_stack(eeg, bands, normalize=True)
    assert xm.shape == (6, 150, 68)


def test_visual_eeg_and_whitening():
    rng = np.random.default_rng(2)
    eeg = rng.normal(size=(12, 17, 1500)).astype(np.float32)
    x100 = prepare_visual_eeg(eeg, band=(0.2, 12.0))
    assert x100.shape == (12, 17, 300)
    W, mu, sd = fit_whitening(x100, n_samples=80)
    xw = apply_whitening(x100, W, mu, sd, n_samples=80)
    assert xw.shape == (12, 17, 80)
    assert np.isfinite(xw).all()


def test_normalize_split_shapes():
    rng = np.random.default_rng(3)
    tr = rng.normal(size=(10, 17, 150)).astype(np.float32)
    va = rng.normal(size=(4, 17, 150)).astype(np.float32)
    tn, vn = normalize_split(tr, va, mode="split")
    assert tn.shape == (10, 150, 17)
    assert vn.shape == (4, 150, 17)
