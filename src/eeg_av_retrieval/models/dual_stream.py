"""Dual-stream causal temporal encoders:
1. TemporalDualEncoder   — 5-family multimodal encoder (G-whisper32, O-whisper32-audiorich, D-clip, H-lowvisual, I-audiorich)
2. MultibandDualEncoder  — 4-band EEG + subject_temporal + 2-layer EEG Transformer + SpecAugment + SWA (B16)
3. AudioFrozenNet        — Whisper-small 145-dim acoustic tracking dual encoder + 2-layer EEG Transformer
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def _unit_temporal_norm(z: torch.Tensor) -> torch.Tensor:
    z = z - z.mean(dim=-1, keepdim=True)
    z = z / (z.std(dim=-1, keepdim=True) + 1e-6)
    return z.flatten(1) / math.sqrt(z.shape[1] * z.shape[2])


class _CausalGatedBlock(nn.Module):
    def __init__(self, ch: int, kernel: int, dilation: int, dropout: float, norm_groups: int = 1):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(ch, 2 * ch, kernel, dilation=dilation)
        self.norm = nn.GroupNorm(norm_groups, ch)
        self.drop = nn.Dropout(dropout)
        self._residual_norm_first = norm_groups == 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.glu(self.conv(F.pad(x, (self.pad, 0))), dim=1)
        if self._residual_norm_first:
            return self.norm(x + self.drop(y))
        return x + self.drop(self.norm(y))


# ---------------------------------------------------------------------------
# 1. Multi-family causal temporal dual encoder (5 families x 12 seeds = 60)
# ---------------------------------------------------------------------------
@dataclass
class TemporalDualConfig:
    hidden: int = 128
    latent: int = 32
    blocks: int = 4
    kernel: int = 5
    dropout: float = 0.5
    in_dropout: float = 0.5
    eeg_kernel: int = 9
    n_channels: int = 17
    batch: int = 256
    epochs: int = 30
    stop_epoch: int = 22
    lr: float = 0.002
    wd: float = 0.05
    noise: float = 0.0
    multipos: int = 16
    splice: float = 1.0
    seed: int = 0
    extra: dict = field(default_factory=dict)


class _TemporalStimEncoder(nn.Module):
    def __init__(self, n_features: int, cfg: TemporalDualConfig):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(cfg.in_dropout), nn.Linear(n_features, cfg.hidden))
        self.blocks = nn.ModuleList([
            _CausalGatedBlock(cfg.hidden, cfg.kernel, 2 ** i, cfg.dropout, norm_groups=1)
            for i in range(cfg.blocks)
        ])
        self.out = nn.Conv1d(cfg.hidden, cfg.latent, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x).transpose(1, 2)
        for blk in self.blocks:
            h = blk(h)
        return self.out(h)


class _TemporalEEGEncoder(nn.Module):
    def __init__(self, n_subjects: int, cfg: TemporalDualConfig):
        super().__init__()
        self.spatial = nn.Parameter(torch.randn(n_subjects, cfg.latent, cfg.n_channels) * 0.1)
        self.shared_spatial = nn.Parameter(torch.randn(cfg.latent, cfg.n_channels) * 0.1)
        k = cfg.eeg_kernel
        self.temporal = nn.Conv1d(cfg.latent, cfg.latent, k, padding=k // 2, groups=cfg.latent)

    def forward(self, eeg: torch.Tensor, subj: torch.Tensor) -> torch.Tensor:
        return self.temporal(torch.einsum("bkc,btc->bkt", self.spatial[subj] + self.shared_spatial, eeg))


class TemporalDualEncoder:
    """Multi-positive InfoNCE dual encoder with matched EEG/stimulus splice augmentation."""

    def __init__(self, features: NDArray, subjects: Sequence[str], cfg: TemporalDualConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.subjects = list(subjects)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.features = torch.as_tensor(np.asarray(features, dtype=np.float32), device=device)
        self.stim = _TemporalStimEncoder(self.features.shape[-1], cfg).to(device)
        self.eeg = _TemporalEEGEncoder(len(self.subjects), cfg).to(device)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07), device=device))

    def fit(self, train_eeg: Mapping[str, NDArray], train_ids: Mapping[str, NDArray], log=None) -> "TemporalDualEncoder":
        cfg, dev = self.cfg, self.device
        eeg_all = torch.as_tensor(np.concatenate([train_eeg[s] for s in self.subjects]), device=dev)
        vid_all = torch.as_tensor(np.concatenate([train_ids[s] for s in self.subjects]), device=dev).long()
        sub_all = torch.as_tensor(
            np.concatenate([np.full(len(train_ids[s]), i) for i, s in enumerate(self.subjects)]),
            device=dev,
        ).long()
        params = list(self.stim.parameters()) + list(self.eeg.parameters()) + [self.log_temp]
        opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.wd)

        vnp = vid_all.cpu().numpy()
        videos = np.unique(vnp)
        trials_of = {int(k): np.flatnonzero(vnp == k) for k in videos}
        trial_of = {(int(v), int(s)): i for i, (v, s) in enumerate(zip(vnp, sub_all.cpu().numpy()))}
        n_steps = eeg_all.shape[1]

        def make_batches():
            order = np.random.permutation(videos)
            out = []
            for i in range(0, len(order) - cfg.multipos + 1, cfg.multipos):
                vids = order[i:i + cfg.multipos]
                out.append((
                    torch.as_tensor(vids, device=dev).long(),
                    torch.as_tensor(np.concatenate([trials_of[int(v)] for v in vids]), device=dev),
                ))
            return out

        def make_splice(vids: torch.Tensor):
            va = vids.cpu().numpy()
            vb = np.random.permutation(va)
            t = int(np.random.randint(30, 121))
            x = torch.cat([
                self.features[torch.as_tensor(va - 1, device=dev)][:, :t],
                self.features[torch.as_tensor(vb - 1, device=dev)][:, t:n_steps],
            ], dim=1)
            ia, ib, col, subj = [], [], [], []
            for k, (a, b) in enumerate(zip(va, vb)):
                if a == b:
                    continue
                for si in range(len(self.subjects)):
                    if (int(a), si) in trial_of and (int(b), si) in trial_of:
                        ia.append(trial_of[(int(a), si)])
                        ib.append(trial_of[(int(b), si)])
                        col.append(k)
                        subj.append(si)
            if not ia:
                return None
            ia_t = torch.as_tensor(ia, device=dev)
            ib_t = torch.as_tensor(ib, device=dev)
            eeg_s = torch.cat([eeg_all[ia_t][:, :t], eeg_all[ib_t][:, t:]], dim=1)
            return x, eeg_s, torch.as_tensor(subj, device=dev), torch.as_tensor(col, device=dev)

        steps = cfg.epochs * max(1, len(make_batches()))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps + 1, pct_start=0.1)
        last = cfg.stop_epoch or cfg.epochs
        for epoch in range(1, last + 1):
            losses = []
            for vids, trials in make_batches():
                x, eeg_b, subj_b = self.features[vids - 1], eeg_all[trials], sub_all[trials]
                pos = (vid_all[trials][:, None] == vids[None, :]).float()
                if cfg.splice > np.random.rand():
                    sp = make_splice(vids)
                    if sp is not None:
                        xs, es, ss, col = sp
                        ps = torch.zeros(len(es), len(vids) + len(xs), device=dev)
                        ps[torch.arange(len(es), device=dev), len(vids) + col] = 1.0
                        pos = torch.cat([torch.cat([pos, torch.zeros(len(pos), len(xs), device=dev)], 1), ps], 0)
                        x = torch.cat([x, xs], 0)
                        eeg_b = torch.cat([eeg_b, es], 0)
                        subj_b = torch.cat([subj_b, ss], 0)
                if cfg.noise > 0.0:
                    eeg_b = eeg_b + cfg.noise * torch.randn_like(eeg_b)
                e = _unit_temporal_norm(self.eeg(eeg_b, subj_b))
                s = _unit_temporal_norm(self.stim(x))
                logits = self.log_temp.exp().clamp(max=100.0) * (e @ s.T)
                l_e2s = F.cross_entropy(logits, pos.argmax(1))
                l_s2e = -((torch.log_softmax(logits, dim=0) * pos).sum(0) / pos.sum(0).clamp(min=1)).mean()
                loss = 0.5 * (l_e2s + l_s2e)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                opt.step()
                sched.step()
                losses.append(float(loss.item()))
            if log and (epoch % 10 == 0 or epoch == last):
                log(f"    epoch {epoch:02d} loss {np.mean(losses):.3f}")
        return self

    @torch.no_grad()
    def score(self, eeg_np: NDArray, subject: str, candidate_ids: NDArray) -> NDArray[np.float64]:
        self.stim.eval()
        self.eeg.eval()
        cands = torch.as_tensor(np.asarray(candidate_ids) - 1, dtype=torch.long, device=self.device)
        s = _unit_temporal_norm(self.stim(self.features[cands]))
        s = s - s.mean(dim=0, keepdim=True)
        x = torch.as_tensor(np.asarray(eeg_np, dtype=np.float32), device=self.device)
        si = torch.full((len(x),), self.subjects.index(subject), dtype=torch.long, device=self.device)
        e = _unit_temporal_norm(self.eeg(x, si))
        return (e @ s.T).double().cpu().numpy()

    def state_dict(self) -> dict:
        return {
            "stim": self.stim.state_dict(),
            "eeg": self.eeg.state_dict(),
            "config": asdict(self.cfg),
            "subjects": self.subjects,
        }

    def load_state_dict(self, state: dict) -> None:
        self.stim.load_state_dict(state["stim"])
        self.eeg.load_state_dict(state["eeg"])
        self.stim.eval()
        self.eeg.eval()


# ---------------------------------------------------------------------------
# 2. Multi-band EEG + Transformer residual + SpecAugment + SWA (B16)
# ---------------------------------------------------------------------------
@dataclass
class MultibandDualConfig:
    n_channels: int = 68
    hidden: int = 128
    latent: int = 32
    blocks: int = 4
    kernel: int = 5
    dropout: float = 0.5
    in_dropout: float = 0.5
    eeg_kernel: int = 9
    subject_temporal: bool = True
    eeg_transformer: bool = True
    tf_dim: int = 64
    tf_heads: int = 4
    tf_layers: int = 2
    tf_dropout: float = 0.1
    epochs: int = 30
    stop_epoch: int = 26
    swa_start: int = 16
    lr: float = 0.002
    wd: float = 0.05
    multipos: int = 16
    splice_prob: float = 1.0
    time_mask: int = 6
    clip_pca_k: int = 32
    seed: int = 0


class _MultibandDualNet(nn.Module):
    def __init__(self, n_features: int, n_subjects: int, cfg: MultibandDualConfig):
        super().__init__()
        self.cfg = cfg
        self.stim_proj = nn.Sequential(nn.Dropout(cfg.in_dropout), nn.Linear(n_features, cfg.hidden))
        self.stim_blocks = nn.ModuleList([
            _CausalGatedBlock(cfg.hidden, cfg.kernel, 2 ** i, cfg.dropout, norm_groups=1)
            for i in range(cfg.blocks)
        ])
        self.stim_head = nn.Conv1d(cfg.hidden, cfg.latent, 1)

        self.subject_spatial = nn.Parameter(torch.randn(n_subjects, cfg.latent, cfg.n_channels) * 0.1)
        self.shared_spatial = nn.Parameter(torch.randn(cfg.latent, cfg.n_channels) * 0.1)
        k = cfg.eeg_kernel
        self.shared_temporal = nn.Conv1d(cfg.latent, cfg.latent, k, padding=k // 2, groups=cfg.latent)
        if cfg.subject_temporal:
            self.subject_temporal_w = nn.Parameter(torch.zeros(n_subjects, cfg.latent, 1, k))
        if cfg.eeg_transformer:
            self.tf_in = nn.Linear(cfg.latent, cfg.tf_dim)
            self.tf_pos = nn.Parameter(0.02 * torch.randn(1, 150, cfg.tf_dim))
            layer = nn.TransformerEncoderLayer(
                cfg.tf_dim, cfg.tf_heads, 2 * cfg.tf_dim, cfg.tf_dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.tf = nn.TransformerEncoder(layer, cfg.tf_layers, enable_nested_tensor=False)
            self.tf_out = nn.Linear(cfg.tf_dim, cfg.latent)
            nn.init.zeros_(self.tf_out.weight)
            nn.init.zeros_(self.tf_out.bias)
        self.log_temp = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_stimulus(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stim_proj(x).transpose(1, 2)
        for blk in self.stim_blocks:
            h = blk(h)
        return self.stim_head(h)

    def encode_eeg(self, eeg: torch.Tensor, subj: torch.Tensor) -> torch.Tensor:
        w = self.subject_spatial[subj] + self.shared_spatial
        h = torch.einsum("bkc,btc->bkt", w, eeg)
        z = self.shared_temporal(h)
        if self.cfg.subject_temporal:
            k = self.cfg.eeg_kernel
            patches = F.pad(h, (k // 2, k // 2)).unfold(dimension=2, size=k, step=1)
            z = z + (patches * self.subject_temporal_w[subj]).sum(dim=-1)
        if self.cfg.eeg_transformer:
            t_out = self.tf(self.tf_in(z.transpose(1, 2)) + self.tf_pos)
            z = z + self.tf_out(t_out).transpose(1, 2)
        return z


class MultibandDualEncoder:
    """Safetensors-backed trainer and scorer for 4-band + EEG Transformer dual branches."""

    def __init__(self, n_features: int, subjects: Sequence[str], cfg: MultibandDualConfig, device: str = "cuda"):
        self.cfg = cfg
        self.subjects = list(subjects)
        self.n_features = n_features
        self.device = device
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.net = _MultibandDualNet(n_features, len(self.subjects), cfg).to(device)

    def fit(
        self,
        stimulus_np: NDArray[np.float32],
        train_eeg: Mapping[str, NDArray[np.float32]],
        train_ids: Mapping[str, NDArray[np.int64]],
    ) -> float:
        cfg, dev = self.cfg, self.device
        feats = torch.as_tensor(stimulus_np, dtype=torch.float32, device=dev)
        eeg_all = torch.as_tensor(np.concatenate([train_eeg[s] for s in self.subjects]), device=dev)
        vid_all = torch.as_tensor(np.concatenate([train_ids[s] for s in self.subjects]), device=dev).long()
        sub_all = torch.as_tensor(
            np.concatenate([np.full(len(train_ids[s]), i) for i, s in enumerate(self.subjects)]),
            device=dev,
        ).long()
        vnp, snp = vid_all.cpu().numpy(), sub_all.cpu().numpy()
        unique_vids = np.unique(vnp)
        trials_of = {int(v): np.flatnonzero(vnp == v) for v in unique_vids}
        trial_of = {(int(v), int(si)): i for i, (v, si) in enumerate(zip(vnp, snp))}
        n_steps = eeg_all.shape[1]

        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
        steps_per_ep = max(1, len(unique_vids) // cfg.multipos)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_ep + 1, pct_start=0.1,
        )
        use_amp = torch.device(dev).type == "cuda"
        swa_sum, swa_count = None, 0

        def make_splice(vids_np: NDArray[np.int64]):
            vb = np.random.permutation(vids_np)
            cut = int(np.random.randint(30, 121))
            x_sp = torch.cat([
                feats[torch.as_tensor(vids_np - 1, device=dev)][:, :cut],
                feats[torch.as_tensor(vb - 1, device=dev)][:, cut:n_steps],
            ], dim=1)
            ia, ib, cols, subs = [], [], [], []
            for k, (a, b) in enumerate(zip(vids_np, vb)):
                if a == b:
                    continue
                for si in range(len(self.subjects)):
                    ka, kb = (int(a), si), (int(b), si)
                    if ka in trial_of and kb in trial_of:
                        ia.append(trial_of[ka])
                        ib.append(trial_of[kb])
                        cols.append(k)
                        subs.append(si)
            if not ia:
                return None
            ia_t = torch.as_tensor(ia, device=dev)
            ib_t = torch.as_tensor(ib, device=dev)
            e_sp = torch.cat([eeg_all[ia_t][:, :cut], eeg_all[ib_t][:, cut:]], dim=1)
            return x_sp, e_sp, torch.as_tensor(subs, device=dev), torch.as_tensor(cols, device=dev)

        for epoch in range(1, cfg.stop_epoch + 1):
            self.net.train()
            order = np.random.permutation(unique_vids)
            for i in range(0, len(order) - cfg.multipos + 1, cfg.multipos):
                vids_np = order[i:i + cfg.multipos]
                vids_t = torch.as_tensor(vids_np, device=dev).long()
                trials = torch.as_tensor(np.concatenate([trials_of[int(v)] for v in vids_np]), device=dev)
                x, eeg_b, subj_b = feats[vids_t - 1], eeg_all[trials], sub_all[trials]
                pos = (vid_all[trials][:, None] == vids_t[None, :]).float()
                if cfg.splice_prob > np.random.rand():
                    sp = make_splice(vids_np)
                    if sp is not None:
                        xs, es, ss, cols = sp
                        ps = torch.zeros(len(es), len(vids_np) + len(xs), device=dev)
                        ps[torch.arange(len(es), device=dev), len(vids_np) + cols] = 1.0
                        pos = torch.cat([torch.cat([pos, torch.zeros(len(pos), len(xs), device=dev)], 1), ps], 0)
                        x = torch.cat([x, xs], 0)
                        eeg_b = torch.cat([eeg_b, es], 0)
                        subj_b = torch.cat([subj_b, ss], 0)
                if cfg.time_mask > 0:
                    width = int(np.random.randint(1, cfg.time_mask + 1))
                    start = int(np.random.randint(0, n_steps - width))
                    eeg_b = eeg_b.clone()
                    eeg_b[:, start:start + width, :] = 0.0
                if use_amp:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        emb_e = _unit_temporal_norm(self.net.encode_eeg(eeg_b, subj_b))
                        emb_s = _unit_temporal_norm(self.net.encode_stimulus(x))
                else:
                    emb_e = _unit_temporal_norm(self.net.encode_eeg(eeg_b, subj_b))
                    emb_s = _unit_temporal_norm(self.net.encode_stimulus(x))
                emb_e, emb_s = emb_e.float(), emb_s.float()
                logits = self.net.log_temp.exp().clamp(max=100.0) * (emb_e @ emb_s.T)
                l_e2s = F.cross_entropy(logits, pos.argmax(1))
                l_s2e = -((torch.log_softmax(logits, dim=0) * pos).sum(0) / pos.sum(0).clamp(min=1)).mean()
                loss = 0.5 * (l_e2s + l_s2e)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
                opt.step()
                sched.step()

            if cfg.swa_start > 0 and epoch >= cfg.swa_start:
                if swa_sum is None:
                    swa_sum = {k: v.detach().float().clone() for k, v in self.net.state_dict().items()}
                else:
                    for k, v in self.net.state_dict().items():
                        swa_sum[k] += v.detach().float()
                swa_count += 1

        if cfg.swa_start > 0 and swa_sum is not None:
            cur = self.net.state_dict()
            self.net.load_state_dict({k: (v / swa_count).to(cur[k].dtype) for k, v in swa_sum.items()})
        return float(self.net.log_temp.exp().clamp(max=100.0).item())

    @torch.no_grad()
    def score(
        self,
        stimulus_np: NDArray[np.float32],
        eeg_np: NDArray[np.float32],
        subject: str,
        candidate_ids: NDArray[np.integer],
    ) -> NDArray[np.float64]:
        self.net.eval()
        feats = torch.as_tensor(stimulus_np, dtype=torch.float32, device=self.device)
        cands = torch.as_tensor(np.asarray(candidate_ids) - 1, dtype=torch.long, device=self.device)
        emb_s = _unit_temporal_norm(self.net.encode_stimulus(feats[cands]))
        emb_s = emb_s - emb_s.mean(dim=0, keepdim=True)
        x = torch.as_tensor(np.asarray(eeg_np, dtype=np.float32), device=self.device)
        si = torch.full((len(x),), self.subjects.index(subject), dtype=torch.long, device=self.device)
        emb_e = _unit_temporal_norm(self.net.encode_eeg(x, si))
        return (emb_e @ emb_s.T).double().cpu().numpy()

    def save_safetensors(self, path: str | Path) -> None:
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}
        save_file(tensors, str(path), metadata={
            "n_features": str(self.n_features),
            "subjects": json.dumps(self.subjects),
            "config": json.dumps(asdict(self.cfg)),
        })

    @classmethod
    def load_safetensors(cls, path: str | Path, device: str = "cuda") -> "MultibandDualEncoder":
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata()
        obj = cls(
            int(meta["n_features"]),
            json.loads(meta["subjects"]),
            MultibandDualConfig(**json.loads(meta["config"])),
            device=device,
        )
        obj.net.load_state_dict(load_file(str(path), device=device))
        obj.net.eval()
        return obj


# ---------------------------------------------------------------------------
# 3. Audio-only temporal Transformer dual encoder (Whisper-small 145-dim)
# ---------------------------------------------------------------------------
class AudioFrozenNet(nn.Module):
    """Causal dilated Gated-Conv1d stimulus encoder + shared/subject spatial + 2-layer EEG Transformer."""

    def __init__(
        self,
        n_features: int = 145,
        n_slots: int = 77,
        n_channels: int = 17,
        n_steps: int = 150,
        hidden: int = 128,
        latent: int = 32,
        kernel: int = 5,
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        eeg_kernel: int = 9,
        tf_dim: int = 64,
        tf_layers: int = 2,
        tf_heads: int = 4,
        tf_dropout: float = 0.1,
        dropout: float = 0.5,
        in_dropout: float = 0.5,
        group_norm_groups: int = 8,
        use_tf: bool = True,
    ):
        super().__init__()
        self.stim_in = nn.Sequential(nn.Dropout(in_dropout), nn.Linear(n_features, hidden))
        self.stim_blocks = nn.Sequential(*[
            _CausalGatedBlock(hidden, kernel, d, dropout, norm_groups=group_norm_groups)
            for d in dilations
        ])
        self.stim_out = nn.Conv1d(hidden, latent, 1)
        self.subject_proj = nn.Parameter(torch.zeros(n_slots, latent, n_channels))
        self.shared_proj = nn.Linear(n_channels, latent, bias=False)
        self.eeg_conv = nn.Conv1d(latent, latent, eeg_kernel, padding=eeg_kernel // 2, groups=latent)
        self.use_tf = use_tf
        if use_tf:
            self.tf_in = nn.Linear(latent, tf_dim)
            self.tf_pos = nn.Parameter(0.02 * torch.randn(1, n_steps, tf_dim))
            layer = nn.TransformerEncoderLayer(
                tf_dim, tf_heads, 2 * tf_dim, tf_dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.tf = nn.TransformerEncoder(layer, tf_layers, enable_nested_tensor=False)
            self.tf_out = nn.Linear(tf_dim, latent)
            nn.init.zeros_(self.tf_out.weight)
            nn.init.zeros_(self.tf_out.bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def encode_stimulus(self, feats: torch.Tensor) -> torch.Tensor:
        h = self.stim_in(feats).transpose(1, 2)
        return _unit_temporal_norm(self.stim_out(self.stim_blocks(h)))

    def encode_eeg(self, x: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        w = self.shared_proj.weight + self.subject_proj[slot]
        z = self.eeg_conv(torch.bmm(w, x))
        if self.use_tf:
            h = self.tf(self.tf_in(z.transpose(1, 2)) + self.tf_pos)
            z = z + self.tf_out(h).transpose(1, 2)
        return _unit_temporal_norm(z)

    @torch.no_grad()
    def score(self, x: torch.Tensor, slot: torch.Tensor, feats: torch.Tensor, batch: int = 4096) -> torch.Tensor:
        self.eval()
        s = self.encode_stimulus(feats)
        s = s - s.mean(dim=0, keepdim=True)
        e = torch.cat([self.encode_eeg(x[i:i + batch], slot[i:i + batch]) for i in range(0, len(x), batch)])
        return e @ s.T
