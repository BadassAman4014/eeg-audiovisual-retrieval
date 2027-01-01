# EEG Audiovisual Retrieval

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-aman4014%2Feeg--audiovisual--retrieval-yellow)](https://huggingface.co/aman4014/eeg-audiovisual-retrieval)
[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](pyproject.toml)

A PyTorch library and multi-family ensemble for matching **3-second, 17-channel (500 Hz) EEG recordings** to **102 candidate 3-second audiovisual clips** (`1001`–`1102`).

> **Model Weights & Assets:** Pretrained checkpoints, packaged stimulus features, and saved score matrices are hosted on Hugging Face Hub at **[aman4014/eeg-audiovisual-retrieval](https://huggingface.co/aman4014/eeg-audiovisual-retrieval)**. This GitHub repository contains source code, training/evaluation scripts, configurations, tests, and benchmark metrics only.

---

## Key Results

Evaluated on `sub-01`–`sub-04` (408 DEV queries, 102 candidates per subject). Blind test performance (`sub-05`/`sub-06`) is withheld and unknown.

- **Best Overall (`Sinkhorn(0.25)` argmax):** **77.94% Top-1** (318/408), **95.59% Top-5** (390/408), **0.8501 MRR** (1.88 mean rank)
- **Best 1-to-1 Bijective (`CSLS-1 + Hungarian`):** **76.72% Top-1** (313/408), **93.38% Top-5** (381/408), **0.8409 MRR** (1.99 mean rank)
- **Independent Query Ranking:** **64.22% Top-1** (262/408), **89.95% Top-5** (367/408), **0.7495 MRR** (2.75 mean rank)

---

## Architecture Overview

The **6-branch Grand Ensemble** fuses row-z-scored similarity matrices from four complementary model families before entropy-regularized **log-Sinkhorn optimal transport** (`tau = 0.25`, `60` iterations):

| Branch | Weight | Seeds | EEG Preprocessing | Stimulus Features | Encoder |
|---|---:|---:|---|---|---|
| `temporal_multifamily` | 0.50 | 60 (5×12) | `0.2–12 Hz`, 17 ch @ 50 Hz, per-split mean removal & channel z-score | Whisper-base L2–L4 PCA, DINOv2-base, CLIP ViT-B/32, log-mel/flux & low-level AV | Causal dilated Gated-Conv1d + shared/subject spatial + depthwise temporal Conv1d |
| `audio_temporal_frozen` | 0.15 | 4 | `0.2–12 Hz`, 17 ch @ 50 Hz, train-only mean/std | Whisper-small L12 (64 PCA on SparrKULee) + envelope (145-dim) | Causal Gated-Conv1d + shared/subject spatial + 2-layer EEG Transformer |
| `av_multiband_tf` | 0.15 | 12 | 4-band `[0.2–4, 4–8, 8–12, 12–22] Hz`, 68 ch @ 50 Hz, per-split norm | Whisper-small 145-dim + CLIP ViT-B/32 PCA-32 (177-dim) | Causal Gated-Conv1d + `subject_temporal` + 2-layer EEG Transformer + SpecAugment + SWA (`16–26`) |
| `visual_transformer_orig` | 0.05 | 4 | DC-remove + FIR decimate 500→100 Hz (`0–0.8 s`), Ledoit-Wolf whitening | CLIP ViT-B/32 `0–0.7 s` mean (512-dim) | 4-layer EEG Transformer pretrained on THINGS-EEG2 |
| `visual_transformer_band` | 0.05 | 4 | `0.2–12 Hz` bandpass + FIR decimate (`0–0.8 s`), Ledoit-Wolf whitening | CLIP ViT-B/32 `0–0.7 s` mean (512-dim) | 4-layer EEG Transformer pretrained on THINGS-EEG2 |
| `ubm_lpft_joint` | 0.10 | 2 | `0.1–75 Hz` FFT + 50/60 Hz notch → 200 Hz, per-trial RobustScaler `[-20, 20]` | CLIP ViT-B/32 (512-dim) + Whisper-small 6-patch audio (145-dim) | Meta FAIR `facebook/universal-brain-base` + attentive pooling, 2-stage LP-FT |

---

## Benchmarks

Machine-readable outputs: [results/ensemble_benchmark.json](results/ensemble_benchmark.json) and [results/postprocess_bench.json](results/postprocess_bench.json).

### DEV Comparison (`sub-01`–`sub-04`, 408 Queries, 102 Candidates)

| Model / Ensemble | Independent (`T1 / T5 / MRR`) | `CSLS(1) + Hungarian` *(unique T1)* | `Sinkhorn(0.25)` argmax |
|---|---|---|---|
| Meta `universal-brain-base` frozen — audio (4s) | 3.68% / 16.42% / 0.1186 | 2.94% / 17.89% / 0.1110 | 3.19% / 14.95% / 0.1105 |
| Meta `universal-brain-base` LP-FT — audio (2s) | 4.41% / 18.38% / 0.1269 | 3.68% / 17.89% / 0.1217 | 3.92% / 15.20% / 0.1171 |
| Meta `universal-brain-base` frozen — visual (4s) | 6.13% / 24.02% / 0.1624 | 7.60% / 24.02% / 0.1740 | 6.86% / 22.55% / 0.1684 |
| Meta `universal-brain-base` frozen — joint (4s) | 8.82% / 26.47% / 0.1902 | 7.60% / 27.21% / 0.1872 | 8.09% / 26.23% / 0.1893 |
| Meta `universal-brain-base` LP-FT — visual (2s) | 8.82% / 30.88% / 0.2058 | 8.82% / 31.13% / 0.2095 | 10.78% / 32.84% / 0.2243 |
| Meta `universal-brain-base` LP-FT — joint (2s) | 11.03% / 31.62% / 0.2330 | 11.03% / 33.82% / 0.2367 | 11.52% / 35.05% / 0.2384 |
| `visual_transformer_orig` (4s) | 11.27% / 30.64% / 0.2251 | 13.97% / 38.48% / 0.2645 | 13.73% / 37.01% / 0.2498 |
| `audio_temporal_frozen` (4s) | 33.09% / 59.56% / 0.4612 | 35.78% / 62.01% / 0.4881 | 38.24% / 64.71% / 0.5133 |
| `core_ensemble_3branch` (`0.70/0.20/0.10`) | 64.46% / 87.01% / 0.7481 | 72.55% / 93.87% / 0.8196 | 75.00% / 94.12% / 0.8317 |
| `core_3branch + 0.10 UBM_frz_joint` | 63.97% / 87.25% / 0.7433 | 73.77% / 93.63% / 0.8248 | 75.74% / 93.87% / 0.8374 |
| `core_3branch + 0.10 UBM_lpft_joint` | 64.46% / 87.50% / 0.7469 | 72.30% / 93.38% / 0.8187 | 76.23% / 94.12% / 0.8402 |
| `core_3branch + 0.15 UBM_lpft_joint` | 63.24% / 87.25% / 0.7405 | 72.06% / 93.14% / 0.8135 | 76.47% / 94.12% / 0.8422 |
| `temporal_multifamily + av_multiband + visual_band` (`0.7/0.2/0.1`) | 64.95% / 89.71% / 0.7556 | 75.25% / 94.12% / 0.8349 | 76.72% / 95.83% / 0.8425 |
| **`grand_ensemble_6branch` (`0.50/0.15/0.05/0.15/0.05/0.10`)** | **64.22% (262) / 89.95% (367) / 0.7495** | **76.72% (313) / 93.38% (381) / 0.8409** | **77.94% (318) / 95.59% (390) / 0.8501** |

Adding 10% weight from the end-to-end fine-tuned Meta `universal-brain-base` foundation encoder to the 5-branch ensemble adds **+1.22% Top-1 (`Sinkhorn`) / +1.47% Top-1 (`CSLS-1+H`)** and **+0.0076 MRR**.

### Meta `facebook/universal-brain-base` 5-Fold Video-Grouped CV

Evaluated across all 6 subjects using the same 5-fold video-grouped split (`seed = 2026`):

| Probe / Fine-Tuning Mode | Independent (`T1 / T5 / MRR`) | `CSLS(1) + H` (`MRR`) | `Sinkhorn(0.35)` (`T1 / T5 / MRR`) |
|---|---|---|---|
| Ridge `registers` → CLIP | 0.57% / 2.55% / 0.0316 | 0.0372 | 0.75% / 3.89% / 0.0395 |
| Ridge `registers` → Audio | 0.69% / 3.15% / 0.0358 | 0.0375 | 0.66% / 3.57% / 0.0365 |
| Ridge `tok_mean_time` → CLIP | 0.64% / 2.90% / 0.0333 | 0.0401 | 0.95% / 5.02% / 0.0486 |
| Ridge `tok_mean_time` → Audio | 0.75% / 4.06% / 0.0401 | 0.0411 | 0.96% / 4.32% / 0.0427 |
| Ridge `tok_mean_chan` → CLIP | 0.62% / 3.12% / 0.0332 | 0.0396 | 0.96% / 5.42% / 0.0492 |
| Ridge `tok_mean_chan` → Audio | 1.19% / 5.29% / 0.0484 | 0.0482 | 1.20% / 5.07% / 0.0493 |
| Frozen Attentive Head — CLIP | 2.03% / 8.50% / 0.0694 | 0.0703 | 2.38% / 9.20% / 0.0749 |
| Frozen Attentive Head — Joint (vis) | 1.59% / 7.16% / 0.0612 | 0.0640 | 2.04% / 7.40% / 0.0662 |
| Frozen Attentive Head — Joint (aud) | 1.00% / 5.40% / 0.0481 | 0.0477 | 1.16% / 5.57% / 0.0493 |
| Frozen Attentive Head — Joint (vis+aud) | 2.08% / 8.01% / 0.0681 | 0.0671 | 2.04% / 8.33% / 0.0693 |
| LP-FT End-to-End — Visual | 2.73% / 11.08% / 0.0868 | 0.0846 | 2.73% / 11.51% / 0.0888 |
| LP-FT End-to-End — Audio | 1.44% / 6.21% / 0.0535 | 0.0513 | 1.56% / 6.27% / 0.0545 |
| **LP-FT End-to-End — Joint (vis+aud)** | **3.13% / 11.01% / 0.0901** | **0.0888** | **3.16% / 11.67% / 0.0910** |

---

## Repository Structure

```text
eeg-audiovisual-retrieval/
├── configs/
│   ├── ensemble.json            # 6-branch ensemble architecture & weights
│   └── ubm.json                 # Meta universal-brain-base LP-FT settings
├── src/eeg_av_retrieval/
│   ├── dsp.py                   # Bandpass, multi-band, Hilbert, FIR decimation, Ledoit-Wolf, UBM 200 Hz prep
│   ├── io.py                    # Train / test / dev-eval dataset loaders
│   ├── stimulus.py              # Stimulus PCA transforms + raw-video feature extractors
│   ├── ranking.py               # Row z-score, fusion, CSLS, Hungarian, log-Sinkhorn OT, ZIP export
│   ├── hub.py                   # Hugging Face Hub download/upload helpers
│   ├── ensemble.py              # EEGRetrieverEnsemble wrapper
│   └── models/
│       ├── dual_stream.py       # TemporalDualEncoder, MultibandDualEncoder, AudioFrozenNet
│       ├── visual_tf.py         # VisualEEGTransformer (THINGS-EEG2 pretrained)
│       └── ubm_adapter.py       # Meta universal-brain-base ridge, attentive head & LP-FT
├── scripts/
│   ├── train_temporal.py        # Train 5-family temporal encoder (60 checkpoints)
│   ├── train_multiband.py       # Train 4-band EEG Transformer branch (12 checkpoints)
│   ├── train_audio_frozen.py    # Train Whisper-small audio Transformer branch (4 checkpoints)
│   ├── train_visual.py          # Fine-tune THINGS-EEG2 visual transformer (--variant orig|band)
│   ├── train_ubm.py             # 5-fold CV & LP-FT fine-tuning for Meta universal-brain-base
│   ├── evaluate.py              # Evaluate all branches + fused ensemble on DEV (sub-01..04)
│   ├── infer.py                 # Raw-EEG inference -> deterministic submission ZIP
│   ├── replay.py                # Zero-GPU replay from packaged score matrices
│   └── upload_hf.py             # Upload model assets to Hugging Face Hub
├── results/
│   ├── ensemble_benchmark.json  # Complete DEV & Meta UBM 5-fold CV metrics
│   └── postprocess_bench.json   # Post-processing comparison suite
└── tests/
    ├── test_dsp.py
    └── test_ranking.py
```

---

## Quickstart

### 1. Install

```bash
pip install -e .                 # Core library (PyTorch / safetensors)
pip install -e ".[media]"        # Optional: raw-video stimulus feature extraction
pip install -e ".[ubm]"          # Optional: Meta universal-brain-base (Python 3.12 env recommended)
pip install -e ".[dev]"          # Optional: pytest unit tests
```

### 2. Fetch Weights, Features & Scores From Hugging Face

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('aman4014/eeg-audiovisual-retrieval', local_dir='.', allow_patterns=['weights/*', 'features/*', 'scores/*'])"
```

### 3. Verify, Replay & Evaluate

```bash
pytest -v
python scripts/replay.py --output outputs/replay --tau 0.25 --iters 60
python scripts/evaluate.py --data-root /path/to/dataset --output results/dev_eval.json
python scripts/infer.py --data-root /path/to/dataset --output outputs/infer --method sinkhorn_argmax --tau 0.25 --device cuda
```

### 4. Retrain Branches From Scratch

```bash
python scripts/train_temporal.py --data-root /path/to/dataset --device cuda
python scripts/train_multiband.py --data-root /path/to/dataset --device cuda
python scripts/train_audio_frozen.py --data-root /path/to/dataset --device cuda
python scripts/train_visual.py --data-root /path/to/dataset --variant orig --device cuda
python scripts/train_visual.py --data-root /path/to/dataset --variant band --device cuda
python scripts/train_ubm.py --data-root /path/to/dataset --mode both --device cuda
```

---

## Citations & License

Released under **CC BY-NC 4.0** (see [LICENSE](LICENSE) and [PROVENANCE.json](PROVENANCE.json)). No raw EEG recordings, stimulus videos, extracted video frames, or withheld test correspondences are included.

- **Meta FAIR `universal-brain-base`:** `facebook/universal-brain-base`
- **SparrKULee / ICASSP 2023 Auditory EEG Decoding Challenge (CC BY-NC 4.0):** Accou, B., et al. (2024). *Data* 9(8), 94. DOI: `10.3390/data9080094`.
- **THINGS-EEG2 (CC BY 4.0):** Gifford, A. T., et al. (2022). *NeuroImage* 264:119754. OSF: `3jk45`.
- **Whisper (Apache-2.0):** `openai/whisper-base`, `openai/whisper-small`
- **DINOv2-base (Apache-2.0):** `facebook/dinov2-base`
- **CLIP ViT-B/32 (MIT):** `openai/clip-vit-base-patch32`
