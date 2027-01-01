"""EEG signal filtering, multi-band decomposition, Hilbert envelopes, whitening, and UBM preprocessing."""
from __future__ import annotations

from math import gcd

import numpy as np
from numpy.typing import NDArray
from scipy.signal import decimate, resample_poly


def _raised_cosine_window(
    freqs: NDArray[np.float64],
    low_hz: float,
    high_hz: float,
    low_transition_hz: float,
    high_transition_hz: float,
) -> NDArray[np.float64]:
    gain = np.ones_like(freqs)
    if low_hz > 0.0:
        lo_start = max(low_hz - low_transition_hz / 2.0, 0.0)
        lo_stop = low_hz + low_transition_hz / 2.0
        gain[freqs <= lo_start] = 0.0
        ramp = (freqs > lo_start) & (freqs < lo_stop)
        gain[ramp] = 0.5 - 0.5 * np.cos(np.pi * (freqs[ramp] - lo_start) / (lo_stop - lo_start))
    hi_start = high_hz - high_transition_hz / 2.0
    hi_stop = high_hz + high_transition_hz / 2.0
    ramp = (freqs > hi_start) & (freqs < hi_stop)
    gain[ramp] *= 0.5 + 0.5 * np.cos(np.pi * (freqs[ramp] - hi_start) / (hi_stop - hi_start))
    gain[freqs >= hi_stop] = 0.0
    return gain


def zero_phase_bandpass(
    eeg: NDArray[np.floating],
    *,
    sample_rate_hz: float = 500.0,
    low_hz: float = 0.2,
    high_hz: float = 12.0,
    low_transition_hz: float = 0.5,
    high_transition_hz: float = 2.0,
    pad_seconds: float = 0.5,
    chunk_size: int = 128,
) -> NDArray[np.float32]:
    """Mirror-padded zero-phase FFT bandpass filter with raised-cosine skirts."""
    x = np.asarray(eeg, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] < 4:
        raise ValueError("Expected EEG shape (trials, channels, samples >= 4)")
    nyquist = sample_rate_hz / 2.0
    if sample_rate_hz <= 0.0 or not (0.0 <= low_hz < high_hz < nyquist):
        raise ValueError("Invalid band edges for given sample rate")
    if not np.isfinite(x).all():
        raise ValueError("EEG contains non-finite values")

    n_samples = x.shape[2]
    pad = min(n_samples - 1, int(round(pad_seconds * sample_rate_hz)))
    total_len = n_samples + 2 * pad
    freqs = np.fft.rfftfreq(total_len, d=1.0 / sample_rate_hz)
    gain = _raised_cosine_window(freqs, low_hz, high_hz, low_transition_hz, high_transition_hz)
    out = np.empty_like(x)
    for start in range(0, len(x), chunk_size):
        seg = x[start:start + chunk_size].astype(np.float64)
        padded = np.pad(seg, ((0, 0), (0, 0), (pad, pad)), mode="reflect") if pad else seg
        filtered = np.fft.irfft(np.fft.rfft(padded, axis=2) * gain, n=total_len, axis=2)
        out[start:start + chunk_size] = filtered[:, :, pad:pad + n_samples]
    return out


def hilbert_envelope(x_band: NDArray[np.floating]) -> NDArray[np.float32]:
    """Analytic log-amplitude envelope via FFT Hilbert transform for (N, C, T)."""
    n = x_band.shape[-1]
    spec = np.fft.fft(np.asarray(x_band, dtype=np.float64), axis=-1)
    h = np.zeros(n, dtype=np.float64)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    analytic = np.fft.ifft(spec * h, axis=-1)
    return np.log(np.abs(analytic) + 1e-6).astype(np.float32)


def prepare_eeg_50hz(
    eeg_500hz: NDArray[np.floating],
    band: tuple[float, float] = (0.2, 12.0),
    *,
    decim: int = 10,
) -> NDArray[np.float32]:
    """Bandpass, decimate 500 -> 50 Hz, remove per-set mean, and z-score channels."""
    f = zero_phase_bandpass(eeg_500hz, sample_rate_hz=500.0, low_hz=band[0], high_hz=band[1])[:, :, ::decim]
    f = f - f.mean(axis=0, keepdims=True)
    f = f / (f.std(axis=(0, 2), keepdims=True) + 1e-8)
    return np.ascontiguousarray(f.transpose(0, 2, 1), dtype=np.float32)


def prepare_band_stack(
    eeg_500hz: NDArray[np.floating],
    bands: tuple[tuple[float, float], ...],
    *,
    decim: int = 10,
    normalize: bool = True,
) -> NDArray[np.float32]:
    """Filter into multiple frequency bands, decimate to 50 Hz, and optionally normalize per split."""
    parts = [
        zero_phase_bandpass(
            eeg_500hz,
            sample_rate_hz=500.0,
            low_hz=lo,
            high_hz=hi,
            low_transition_hz=0.5,
            high_transition_hz=2.0,
        )[:, :, ::decim]
        for lo, hi in bands
    ]
    stacked = np.concatenate(parts, axis=1)
    if not normalize:
        return np.ascontiguousarray(stacked, dtype=np.float32)
    stacked = stacked - stacked.mean(axis=0, keepdims=True)
    stacked = stacked / (stacked.std(axis=(0, 2), keepdims=True) + 1e-8)
    return np.ascontiguousarray(stacked.transpose(0, 2, 1), dtype=np.float32)


def prepare_eeg_mode(eeg_500hz: NDArray[np.floating], mode: str = "base") -> NDArray[np.float32]:
    """Raw per-trial filtered EEG (N, C_out, 150) at 50 Hz before cross-trial normalization."""
    if mode == "base":
        return np.ascontiguousarray(
            zero_phase_bandpass(eeg_500hz, low_hz=0.2, high_hz=12.0)[:, :, ::10],
            dtype=np.float32,
        )
    if mode == "band_0.2_20":
        return np.ascontiguousarray(
            zero_phase_bandpass(eeg_500hz, low_hz=0.2, high_hz=20.0)[:, :, ::10],
            dtype=np.float32,
        )
    if mode == "multiband_4":
        bands = ((0.2, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 22.0))
        return prepare_band_stack(eeg_500hz, bands, decim=10, normalize=False)
    if mode == "hilbert_env":
        slow = zero_phase_bandpass(eeg_500hz, low_hz=0.2, high_hz=12.0)[:, :, ::10]
        envs = [
            hilbert_envelope(
                zero_phase_bandpass(eeg_500hz, low_hz=lo, high_hz=hi, low_transition_hz=1.0, high_transition_hz=2.0)
            )[:, :, ::10]
            for lo, hi in ((4.0, 8.0), (8.0, 13.0), (13.0, 25.0))
        ]
        return np.ascontiguousarray(np.concatenate([slow] + envs, axis=1), dtype=np.float32)
    raise ValueError(f"Unknown EEG preprocessing mode: {mode}")


def fft_bandpass_resample(
    eeg_500hz: NDArray[np.floating],
    *,
    low_hz: float = 0.2,
    high_hz: float = 12.0,
    target_hz: int = 50,
    orig_hz: int = 500,
) -> NDArray[np.float32]:
    """Exact mirror-padded FFT bandpass + resampling matching the frozen audio branch."""
    step = orig_hz // gcd(orig_hz, target_hz)
    x = np.asarray(eeg_500hz, dtype=np.float64)
    n_orig = (x.shape[2] // step) * step
    x = x[:, :, :n_orig]
    n_out = n_orig * target_hz // orig_hz
    flat = x.reshape(-1, n_orig)
    padded = np.concatenate([flat[:, ::-1], flat, flat[:, ::-1]], axis=1)
    spec = np.fft.rfft(padded, axis=1)
    freqs = np.fft.rfftfreq(padded.shape[1], d=1.0 / orig_hz)
    spec[:, (freqs < low_hz) | (freqs > high_hz)] = 0.0
    n_pad_out = padded.shape[1] * target_hz // orig_hz
    spec_out = spec[:, :n_pad_out // 2 + 1]
    y = np.fft.irfft(spec_out, n=n_pad_out, axis=1) * (target_hz / orig_hz)
    center = y[:, n_out:2 * n_out]
    return center.reshape(x.shape[0], x.shape[1], n_out).astype(np.float32)


def prepare_visual_eeg(
    eeg_500hz: NDArray[np.floating],
    band: tuple[float, float] | None = (0.2, 12.0),
) -> NDArray[np.float32]:
    """Per-recording DC removal, optional zero-phase bandpass, and FIR decimation 500 -> 100 Hz."""
    x = np.asarray(eeg_500hz, dtype=np.float64)
    x = x - x.mean(axis=2, keepdims=True)
    if band is not None:
        x = zero_phase_bandpass(
            x.astype(np.float32),
            sample_rate_hz=500.0,
            low_hz=band[0],
            high_hz=band[1],
            high_transition_hz=4.0,
        ).astype(np.float64)
    return decimate(x, 5, axis=-1, ftype="fir", zero_phase=True).astype(np.float32)


def fit_whitening(
    eeg_train: NDArray[np.floating],
    n_samples: int = 80,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Ledoit-Wolf shrinkage spatial whitening matrix and channel z-score statistics."""
    x = np.asarray(eeg_train, dtype=np.float64)
    flat = x.transpose(0, 2, 1).reshape(-1, x.shape[1])
    flat = flat - flat.mean(axis=0, keepdims=True)
    n, p = flat.shape
    emp = flat.T @ flat / n
    mu_trace = np.trace(emp) / p
    x2 = flat ** 2
    delta_sq = np.sum((flat.T @ flat) ** 2) / (n ** 2)
    beta = (np.sum(x2.T @ x2) / n - delta_sq) / (p * n)
    delta = (delta_sq - 2.0 * mu_trace * np.trace(emp) + p * (mu_trace ** 2)) / p
    shrink = 0.0 if beta == 0.0 else float(min(beta, delta) / delta)
    cov = (1.0 - shrink) * emp + shrink * mu_trace * np.eye(p, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.clip(eigvals, 1e-12, None)
    matrix = eigvecs @ np.diag(eigvals ** -0.5) @ eigvecs.T
    whitened = np.einsum("cd,ndt->nct", matrix, x)[:, :, :n_samples]
    return matrix, whitened.mean(axis=(0, 2), keepdims=True), whitened.std(axis=(0, 2), keepdims=True)


def apply_whitening(
    eeg: NDArray[np.floating],
    matrix: NDArray[np.float64],
    mean: NDArray[np.float64],
    std: NDArray[np.float64],
    n_samples: int = 80,
) -> NDArray[np.float32]:
    whitened = np.einsum("cd,ndt->nct", matrix, np.asarray(eeg, dtype=np.float64))[:, :, :n_samples]
    return ((whitened - mean) / (std + 1e-12)).astype(np.float32)


def normalize_split(
    train_arr: NDArray[np.floating],
    val_arr: NDArray[np.floating],
    mode: str = "split",
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Normalize (N, C, T) arrays -> (N, T, C) float32 without train/val leakage."""
    if mode == "split":
        def _norm(x: NDArray[np.floating]) -> NDArray[np.float32]:
            y = x - x.mean(axis=0, keepdims=True)
            y = y / (y.std(axis=(0, 2), keepdims=True) + 1e-8)
            return np.ascontiguousarray(y.transpose(0, 2, 1), dtype=np.float32)
        return _norm(train_arr), _norm(val_arr)
    if mode == "train_only":
        mu = train_arr.mean(axis=0, keepdims=True)
        sd = (train_arr - mu).std(axis=(0, 2), keepdims=True) + 1e-8
        return (
            np.ascontiguousarray(((train_arr - mu) / sd).transpose(0, 2, 1), dtype=np.float32),
            np.ascontiguousarray(((val_arr - mu) / sd).transpose(0, 2, 1), dtype=np.float32),
        )
    raise ValueError(f"Unknown normalization mode: {mode}")


def preprocess_eeg_for_ubm(eeg_500hz: NDArray[np.floating]) -> NDArray[np.float32]:
    """Per-trial preprocessing for Meta facebook/universal-brain-base (0.1-75 Hz, 50/60 Hz notch, 200 Hz)."""
    n, c, _ = eeg_500hz.shape
    pad = 1500
    out = np.empty((n, c, 600), dtype=np.float32)
    chunk = 64
    for i0 in range(0, n, chunk):
        arr = np.asarray(eeg_500hz[i0:i0 + chunk], dtype=np.float64)
        padded = np.pad(arr, ((0, 0), (0, 0), (pad, pad)), mode="reflect")
        freqs = np.fft.rfftfreq(padded.shape[-1], d=1.0 / 500.0)
        gain = np.ones_like(freqs)
        lo_s, lo_e = 0.05, 0.25
        gain[freqs <= lo_s] = 0.0
        rm = (freqs > lo_s) & (freqs < lo_e)
        gain[rm] = 0.5 - 0.5 * np.cos(np.pi * (freqs[rm] - lo_s) / (lo_e - lo_s))
        hi_s, hi_e = 73.0, 77.0
        rm = (freqs > hi_s) & (freqs < hi_e)
        gain[rm] *= 0.5 + 0.5 * np.cos(np.pi * (freqs[rm] - hi_s) / (hi_e - hi_s))
        gain[freqs >= hi_e] = 0.0
        for nf in (50.0, 60.0):
            gain *= 1.0 - np.exp(-0.5 * ((freqs - nf) / 1.5) ** 2)
        filt = np.fft.irfft(np.fft.rfft(padded, axis=-1) * gain, n=padded.shape[-1], axis=-1)
        ds = resample_poly(filt, up=2, down=5, axis=-1)
        crop = ds[:, :, 600:1200]
        med = np.median(crop, axis=-1, keepdims=True)
        q25 = np.percentile(crop, 25, axis=-1, keepdims=True)
        q75 = np.percentile(crop, 75, axis=-1, keepdims=True)
        iqr = np.where((q75 - q25) > 1e-12, q75 - q25, 1.0)
        out[i0:i0 + chunk] = np.clip((crop - med) / iqr, -20.0, 20.0).astype(np.float32)
    return out
