"""Stimulus feature extraction (50 Hz audiovisual grid) and training-only PCA transforms."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

GRID_HZ = 50
GRID_T = 150
FRAME_GRID_FPS = 30
FRAME_GRID_N = 90
AUDIO_SR = 16000
AUDIO_SECONDS = 3.2
EMBED_FPS = 10
EMBED_N = 30
LOWLEVEL_VISUAL_COLUMNS = 59

TRAIN_VIDEO_IDS = np.arange(1, 1001, dtype=np.int64)
ALL_VIDEO_IDS = np.arange(1, 1103, dtype=np.int64)

WHISPER_BASE = {"name": "openai/whisper-base", "revision": "e37978b90ca9030d5170a5c07aadb050351a65bb"}
DINOV2_BASE = {"name": "facebook/dinov2-base", "revision": "f9e44c814b77203eaa57a6bdbbd535f21ede1415"}
CLIP_B32 = {"name": "openai/clip-vit-base-patch32", "revision": "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"}
IMAGE_MODELS = {"dinov2-base": DINOV2_BASE, "clip-b32": CLIP_B32}


# ---------------------------------------------------------------------------
# Lightweight PCA / standardization transforms (used by dual-stream branches)
# ---------------------------------------------------------------------------
def fit_stimulus_transform(
    audio_features: NDArray[np.floating],
    clip_embeddings: NDArray[np.floating],
    fit_video_ids: NDArray[np.integer],
    *,
    clip_pca_k: int = 32,
) -> dict[str, NDArray[np.float32]]:
    """Fit audio z-scoring and optional CLIP PCA strictly on 1-based training video IDs."""
    mask = np.isin(np.arange(1, len(audio_features) + 1), np.asarray(fit_video_ids))
    if not mask.any():
        raise ValueError("Training video ID mask is empty")
    af = np.asarray(audio_features, dtype=np.float32)
    transform: dict[str, NDArray[np.float32]] = {
        "audio_mean": af[mask].mean(axis=(0, 1), keepdims=True).astype(np.float32),
        "audio_std": (af[mask].std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32),
    }
    if clip_pca_k > 0:
        ce = np.asarray(clip_embeddings, dtype=np.float32)
        c_tr = ce[mask]
        c_mu = c_tr.mean(axis=0).astype(np.float32)
        _, _, vt = np.linalg.svd(c_tr - c_mu, full_matrices=False)
        basis = vt[:clip_pca_k].astype(np.float32)
        proj = (ce - c_mu) @ basis.T
        transform.update({
            "clip_mean": c_mu,
            "clip_basis": basis,
            "clip_proj_mean": proj[mask].mean(axis=0, keepdims=True).astype(np.float32),
            "clip_proj_std": (proj[mask].std(axis=0, keepdims=True) + 1e-6).astype(np.float32),
        })
    return transform


def apply_stimulus_transform(
    audio_features: NDArray[np.floating],
    clip_embeddings: NDArray[np.floating] | None,
    transform: dict[str, NDArray[np.float32]],
) -> NDArray[np.float32]:
    af = np.asarray(audio_features, dtype=np.float32)
    out = ((af - transform["audio_mean"]) / transform["audio_std"]).astype(np.float32)
    if "clip_basis" in transform:
        if clip_embeddings is None:
            raise ValueError("clip_embeddings required when clip_basis is present")
        ce = np.asarray(clip_embeddings, dtype=np.float32)
        z = (ce - transform["clip_mean"]) @ transform["clip_basis"].T
        z = (z - transform["clip_proj_mean"]) / transform["clip_proj_std"]
        z_seq = np.broadcast_to(z[:, None, :], (len(af), af.shape[1], z.shape[-1])).astype(np.float32)
        out = np.concatenate([out, z_seq], axis=-1)
    return out


def save_transform(transform: dict[str, NDArray[np.float32]], path: str | Path) -> None:
    np.savez(path, **transform)


def load_transform(path: str | Path) -> dict[str, NDArray[np.float32]]:
    with np.load(path, allow_pickle=False) as arc:
        return {k: arc[k].astype(np.float32) for k in arc.files}


def make_audio_6patch(vf_raw: NDArray[np.floating], fit_ids: NDArray[np.integer]) -> NDArray[np.float32]:
    """Pool (V, 150, 145) Whisper-small features to 6 x 0.5 s patches, scaled on fit_ids."""
    mask = np.isin(np.arange(1, len(vf_raw) + 1), fit_ids)
    mu = vf_raw[mask].mean(axis=(0, 1), keepdims=True)
    sd = vf_raw[mask].std(axis=(0, 1), keepdims=True) + 1e-6
    return ((vf_raw - mu) / sd).reshape(len(vf_raw), 6, 25, -1).mean(axis=2).astype(np.float32)


def make_audio_summary_pca(vf_raw: NDArray[np.floating], fit_ids: NDArray[np.integer], k: int = 64) -> NDArray[np.float32]:
    """Mean+std audio summary projected onto training-only PCA-k and L2-normalized."""
    summ = np.concatenate([vf_raw.mean(axis=1), vf_raw.std(axis=1)], axis=-1).astype(np.float32)
    has = vf_raw[:, :, 0].max(axis=1) > 1e-6
    mask = np.isin(np.arange(1, len(vf_raw) + 1), fit_ids) & has
    mu = summ[mask].mean(0)
    _, _, vt = np.linalg.svd(summ[mask] - mu, full_matrices=False)
    z = (summ - mu) @ vt[:k].T
    return (z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


# ---------------------------------------------------------------------------
# Full raw-video stimulus feature extraction (requires [media] extra)
# ---------------------------------------------------------------------------
def video_path(stimuli_root: str | Path, video_id: int) -> Path:
    root = Path(stimuli_root)
    folder = "stimuli_train" if video_id <= 1000 else "stimuli_test"
    return root / folder / f"{video_id:04d}.mp4"


def decode_video(path: str | Path) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    import av
    import cv2

    frames, times = [], []
    with av.open(str(path), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        for frame in container.decode(video=0):
            t = float(frame.pts * stream.time_base) if frame.pts is not None else len(frames) / 30.0
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(t)
    if not frames:
        raise ValueError(f"No video frames in {path}")
    times_arr = np.asarray(times) - times[0]
    grid = np.arange(FRAME_GRID_N) / FRAME_GRID_FPS
    index = np.clip(np.searchsorted(times_arr, grid + 1e-6, side="right") - 1, 0, len(frames) - 1)
    gray = np.empty((FRAME_GRID_N, 64, 64), np.uint8)
    rgb = np.empty((FRAME_GRID_N, 32, 32, 3), np.uint8)
    for k, i in enumerate(index):
        gray[k] = cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA)
        rgb[k] = cv2.resize(frames[i], (32, 32), interpolation=cv2.INTER_AREA)
    return gray, rgb


def decode_audio(path: str | Path) -> tuple[NDArray[np.float32], bool]:
    import av

    n = int(AUDIO_SECONDS * AUDIO_SR)
    wave = np.zeros(n, np.float32)
    with av.open(str(path), metadata_errors="ignore") as container:
        if not container.streams.audio:
            return wave, False
        resampler = av.AudioResampler(format="flt", layout="mono", rate=AUDIO_SR)
        chunks = []
        for frame in container.decode(audio=0):
            chunks += [o.to_ndarray().reshape(-1) for o in resampler.resample(frame)]
        chunks += [o.to_ndarray().reshape(-1) for o in resampler.resample(None)]
    if not chunks:
        return wave, False
    audio = np.concatenate(chunks).astype(np.float32)[:n]
    wave[:len(audio)] = audio
    return wave, bool(np.abs(audio).max() > 1e-5)


def _mel_filterbank(n_mels: int = 32, n_fft: int = 512, fmin: float = 50.0, fmax: float = 8000.0) -> NDArray[np.float32]:
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)  # noqa: E731
    mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)  # noqa: E731
    hz = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1.0 / AUDIO_SR)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for m in range(n_mels):
        fb[m] = np.maximum(0, np.minimum((bins - hz[m]) / (hz[m + 1] - hz[m]), (hz[m + 2] - bins) / (hz[m + 2] - hz[m + 1])))
    return fb


def audio_mel_envelope(wave: NDArray[np.floating], has_audio: bool) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    fb = _mel_filterbank()
    hop = AUDIO_SR // 100
    mel = np.zeros((300, fb.shape[0]), np.float32)
    env = np.zeros(300, np.float32)
    if not has_audio:
        return mel, env
    audio = np.pad(np.asarray(wave, np.float32), (0, 512))
    window = np.hanning(512).astype(np.float32)
    for k in range(300):
        seg = audio[k * hop:k * hop + 512] * window
        mel[k] = np.log(fb @ (np.abs(np.fft.rfft(seg)) ** 2) + 1e-8)
        env[k] = np.sqrt(np.mean(audio[k * hop:(k + 1) * hop] ** 2))
    return mel, env


def lowlevel_features(gray, rgb, mel, env, has_audio, grid: int = 4) -> NDArray[np.float32]:
    gray = np.asarray(gray, np.float32) / 255.0
    rgb = np.asarray(rgb, np.float32) / 255.0
    n_vid = gray.shape[0]
    frame_index = np.minimum((np.arange(GRID_T) / GRID_HZ * FRAME_GRID_FPS).astype(int), FRAME_GRID_N - 1)
    b = 64 // grid
    lum_grid = gray.reshape(n_vid, FRAME_GRID_N, grid, b, grid, b).mean(axis=(3, 5)).reshape(n_vid, FRAME_GRID_N, -1)
    lum = gray.mean(axis=(2, 3))[..., None]
    con = gray.std(axis=(2, 3))[..., None]
    diff = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    diff_grid = diff.reshape(n_vid, FRAME_GRID_N, grid, b, grid, b).mean(axis=(3, 5)).reshape(n_vid, FRAME_GRID_N, -1)
    diff_g = diff.mean(axis=(2, 3))[..., None]
    edge = (np.abs(np.diff(gray, axis=2)).mean(axis=(2, 3)) + np.abs(np.diff(gray, axis=3)).mean(axis=(2, 3)))[..., None]
    r, g, bl = rgb[..., 0].mean((2, 3)), rgb[..., 1].mean((2, 3)), rgb[..., 2].mean((2, 3))
    color = np.stack([r - g, bl - (r + g) / 2, (r + g + bl) / 3], axis=-1)
    sat = (rgb.max(-1) - rgb.min(-1)).mean((2, 3))[..., None]
    cut = (diff_g > 0.08).astype(np.float32)
    per_frame = np.concatenate([lum, con, lum_grid, diff_g, diff_grid, edge, color, sat, cut], axis=-1)
    feats = per_frame[:, frame_index]
    first = np.concatenate([np.ones((n_vid, 1)), lum[:, 0], con[:, 0], edge[:, 0], lum_grid[:, 0], color[:, 0], sat[:, 0]], -1)
    onset = np.zeros((n_vid, GRID_T, first.shape[1]), np.float32)
    onset[:, 0] = first
    step = 100 // GRID_HZ
    mel = np.asarray(mel, np.float32)[:, :GRID_T * step].reshape(n_vid, GRID_T, step, -1).mean(2)
    envl = np.log(np.asarray(env, np.float32) + 1e-4)[..., None][:, :GRID_T * step].reshape(n_vid, GRID_T, step, -1).mean(2)
    has = np.asarray(has_audio, bool)
    if has.any():
        mel = np.where(has[:, None, None], mel, mel[has].mean((0, 1)))
        envl = np.where(has[:, None, None], envl, envl[has].mean())
    onset_a = np.maximum(np.diff(envl, axis=1, prepend=envl[:, :1]), 0)
    return np.concatenate([feats, onset, envl, onset_a, mel], axis=-1).astype(np.float32)


def standardize(feats: NDArray, video_ids: NDArray, fit_ids: Iterable[int] = TRAIN_VIDEO_IDS) -> NDArray[np.float32]:
    mask = np.isin(video_ids, np.asarray(list(fit_ids)))
    mu = feats[mask].mean(axis=(0, 1), keepdims=True)
    sd = feats[mask].std(axis=(0, 1), keepdims=True) + 1e-6
    return ((feats - mu) / sd).astype(np.float32)


def _to_grid(h: NDArray, frame_rate: float) -> NDArray:
    t_src = (np.arange(len(h)) + 0.5) / frame_rate
    t_dst = (np.arange(GRID_T) + 0.5) / GRID_HZ
    idx = np.clip(np.searchsorted(t_src, t_dst) - 1, 0, len(h) - 2)
    w = np.clip((t_dst - t_src[idx]) / (t_src[idx + 1] - t_src[idx]), 0, 1)[:, None]
    return (1 - w) * h[idx] + w * h[idx + 1]


def whisper_hidden_states(
    waves: NDArray,
    layers: Iterable[int],
    *,
    model: dict = WHISPER_BASE,
    device: str = "cuda",
    batch: int = 16,
) -> dict[int, NDArray[np.float16]]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import WhisperFeatureExtractor, WhisperModel

    path = snapshot_download(model["name"], revision=model["revision"], allow_patterns=["*.json", "*.safetensors", "*.txt"])
    fe = WhisperFeatureExtractor.from_pretrained(path)
    dtype = torch.float16 if device == "cuda" else torch.float32
    enc = WhisperModel.from_pretrained(path, dtype=dtype).encoder.to(device).eval()
    layers = list(layers)
    out = {li: np.zeros((len(waves), GRID_T, enc.config.d_model), np.float16) for li in layers}
    with torch.no_grad():
        for b0 in range(0, len(waves), batch):
            chunk = [np.asarray(w, np.float32) for w in waves[b0:b0 + batch]]
            x = fe(chunk, sampling_rate=AUDIO_SR, return_tensors="pt").input_features.to(device, dtype)
            hs = enc(x, output_hidden_states=True).hidden_states
            for li in layers:
                arr = hs[li][:, :int(AUDIO_SECONDS * 50) + 1].float().cpu().numpy()
                for k in range(arr.shape[0]):
                    out[li][b0 + k] = _to_grid(arr[k][:int(AUDIO_SECONDS * 50)], 50.0).astype(np.float16)
    return out


def pca_reduce(hidden: NDArray, has_audio: NDArray, k: int = 64, train_count: int = 1000) -> NDArray[np.float32]:
    h = np.asarray(hidden, np.float32)
    has = np.asarray(has_audio, bool)
    train = h[:train_count][has[:train_count]].reshape(-1, h.shape[-1])
    mu = train.mean(0)
    _, _, vt = np.linalg.svd(train[::4] - mu, full_matrices=False)
    z = (h - mu) @ vt[:k].T
    z[~has] = 0.0
    return standardize(z, np.arange(1, len(h) + 1), np.arange(1, train_count + 1))


def audio_rich_features(waves: NDArray, has_audio: NDArray, n_mels: int = 64, train_count: int = 1000) -> NDArray[np.float32]:
    n_fft, hop, win = 512, 160, 400
    window = np.zeros(n_fft, np.float32)
    window[(n_fft - win) // 2:(n_fft - win) // 2 + win] = np.hanning(win + 1)[:-1]
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)  # noqa: E731
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)  # noqa: E731
    hz = mel2hz(np.linspace(hz2mel(30.0), hz2mel(8000.0), n_mels + 2))
    bins = np.fft.rfftfreq(n_fft, 1 / AUDIO_SR)
    fb = np.zeros((n_mels, len(bins)), np.float32)
    for m in range(n_mels):
        fb[m] = np.maximum(0, np.minimum((bins - hz[m]) / (hz[m + 1] - hz[m]), (hz[m + 2] - bins) / (hz[m + 2] - hz[m + 1])))
    out = np.zeros((len(waves), GRID_T, 2 * n_mels), np.float32)
    starts = np.arange(300) * hop
    for v, wave in enumerate(waves):
        x = np.pad(np.asarray(wave, np.float32), (n_fft // 2, n_fft // 2), mode="reflect")
        frames = np.stack([x[s:s + n_fft] for s in starts]) * window
        mel = np.log(np.abs(np.fft.rfft(frames, axis=1)) ** 2 @ fb.T + 1e-6)
        flux = np.maximum(np.diff(mel, axis=0, prepend=mel[:1]), 0)
        out[v] = np.concatenate([mel, flux], 1).reshape(GRID_T, 2, -1).mean(1)
    has = np.asarray(has_audio, bool)
    out[~has] = out[:train_count][has[:train_count]].mean((0, 1))
    return standardize(out, np.arange(1, len(out) + 1), np.arange(1, train_count + 1))


def decode_frames_10fps(path: str | Path) -> NDArray[np.uint8]:
    import av

    frames, times = [], []
    with av.open(str(path), metadata_errors="ignore") as container:
        stream = container.streams.video[0]
        for frame in container.decode(video=0):
            frames.append(frame.to_ndarray(format="rgb24"))
            times.append(float(frame.pts * stream.time_base) if frame.pts is not None else len(times) / 30.0)
    times_arr = np.asarray(times) - times[0]
    idx = np.clip(np.searchsorted(times_arr, np.arange(EMBED_N) / EMBED_FPS + 1e-6, side="right") - 1, 0, len(frames) - 1)
    return np.stack([frames[i] for i in idx])


def image_embeddings(
    stimuli_root: str | Path,
    model: dict,
    *,
    device: str = "cuda",
    video_ids: Iterable[int] = ALL_VIDEO_IDS,
) -> NDArray[np.float32]:
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoImageProcessor, AutoModel, CLIPVisionModelWithProjection

    patterns = ["*.json", "*.txt", "*.safetensors"]
    path = snapshot_download(model["name"], revision=model["revision"], allow_patterns=patterns)
    if not list(Path(path).glob("*.safetensors")):
        path = snapshot_download(model["name"], revision=model["revision"], allow_patterns=patterns + ["pytorch_model.bin"])
    processor = AutoImageProcessor.from_pretrained(path)
    dtype = torch.float16 if device == "cuda" else torch.float32
    is_clip = "clip" in model["name"]
    cls = CLIPVisionModelWithProjection if is_clip else AutoModel
    net = cls.from_pretrained(path, dtype=dtype).to(device).eval()
    out = []
    with torch.no_grad():
        for vid in video_ids:
            frames = decode_frames_10fps(video_path(stimuli_root, int(vid)))
            x = processor(images=list(frames), return_tensors="pt")["pixel_values"].to(device, dtype)
            res = net(pixel_values=x)
            out.append((res.image_embeds if is_clip else res.pooler_output).float().cpu().numpy())
    return np.stack(out).astype(np.float32)


def visual_pca_grid(embeddings: NDArray, k: int = 16, train_count: int = 1000) -> NDArray[np.float32]:
    emb = np.asarray(embeddings, np.float32)
    train = emb[:train_count].reshape(-1, emb.shape[-1])
    mu = train.mean(0)
    _, _, vt = np.linalg.svd(train - mu, full_matrices=False)
    z = (emb - mu) @ vt[:k].T
    z = (z - z[:train_count].mean((0, 1))) / z[:train_count].std((0, 1))
    grid = np.minimum((np.arange(GRID_T) / GRID_HZ * EMBED_FPS).astype(int), emb.shape[1] - 1)
    return z[:, grid].astype(np.float32)


def build_multifamily_features(data_root: Path, cache: Path, spec: dict, device: str, log=print) -> NDArray[np.float32]:
    """Construct the 50 Hz feature bank for one temporal_multifamily sub-family."""
    cache.mkdir(parents=True, exist_ok=True)
    raw_path = cache / "stimulus-raw.npz"
    if not raw_path.exists():
        log("Decoding 1102 stimulus videos ...")
        gray, rgb, waves, has = [], [], [], []
        for vid in ALL_VIDEO_IDS:
            path = video_path(data_root, int(vid))
            g, r = decode_video(path)
            w, h = decode_audio(path)
            gray.append(g)
            rgb.append(r)
            waves.append(w)
            has.append(h)
        np.savez(raw_path, gray=np.stack(gray), rgb=np.stack(rgb), wave=np.stack(waves), has_audio=np.asarray(has))
    raw = np.load(raw_path)
    has = raw["has_audio"]
    mel_env = [audio_mel_envelope(w, h) for w, h in zip(raw["wave"], has)]
    low = lowlevel_features(
        raw["gray"], raw["rgb"], np.stack([m for m, _ in mel_env]), np.stack([e for _, e in mel_env]), has
    )
    low = standardize(low, ALL_VIDEO_IDS, TRAIN_VIDEO_IDS)
    parts = [low[..., :LOWLEVEL_VISUAL_COLUMNS] if spec.get("lowlevel", "full") == "visual" else low]
    layers = spec["whisper_layers"]
    wpath = cache / f"whisper-base-{'-'.join(map(str, layers))}.npz"
    if not wpath.exists():
        log("Extracting Whisper-base hidden states ...")
        hs = whisper_hidden_states(raw["wave"], layers, device=device)
        np.savez(wpath, **{f"layer{li}": h for li, h in hs.items()})
    hs = np.load(wpath)
    for li in layers:
        parts.append(pca_reduce(hs[f"layer{li}"], has, k=spec["pca"]))
    if spec.get("audio_rich"):
        apath = cache / "audio-rich.npy"
        if not apath.exists():
            np.save(apath, audio_rich_features(raw["wave"], has))
        parts.append(np.load(apath))
    for item in spec.get("visual", []):
        mspec = IMAGE_MODELS[item["model"]]
        vpath = cache / f"{item['model']}-10fps.npy"
        if not vpath.exists():
            log(f"Extracting {mspec['name']} frame embeddings ...")
            np.save(vpath, image_embeddings(data_root, mspec, device=device).astype(np.float16))
        parts.append(visual_pca_grid(np.load(vpath).astype(np.float32), k=item.get("k", 16)))
    return np.concatenate(parts, -1).astype(np.float32)
