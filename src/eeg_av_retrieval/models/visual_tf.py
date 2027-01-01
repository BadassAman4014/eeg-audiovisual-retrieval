"""THINGS-EEG2 pretrained visual EEG transformer (maps 0-0.8 s EEG @100 Hz -> CLIP ViT-B/32 512-dim)."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


@dataclass
class VisualTransformerConfig:
    n_channels: int = 17
    n_samples: int = 80
    patch: int = 5
    d_model: int = 128
    depth: int = 4
    heads: int = 4
    dropout: float = 0.1
    n_slots: int = 16
    band_low_hz: float | None = 0.2
    band_high_hz: float | None = 12.0
    lr: float = 1e-4
    wd: float = 0.05
    batch: int = 256
    max_epochs: int = 60
    patience: int = 12
    inner_fraction: float = 0.1
    inner_seed: int = 0
    seed: int = 0


class _VisualTransformerNet(nn.Module):
    def __init__(self, cfg: VisualTransformerConfig):
        super().__init__()
        self.patch = cfg.patch
        n_patches = cfg.n_samples // cfg.patch
        self.subject_mix = nn.Parameter(torch.eye(cfg.n_channels).repeat(cfg.n_slots, 1, 1))
        self.subject_token = nn.Parameter(torch.zeros(cfg.n_slots, cfg.d_model))
        self.patch_embed = nn.Linear(cfg.patch, cfg.d_model)
        self.channel_pos = nn.Parameter(0.02 * torch.randn(cfg.n_channels, 1, cfg.d_model))
        self.time_pos = nn.Parameter(0.02 * torch.randn(1, n_patches, cfg.d_model))
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.heads, 4 * cfg.d_model, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, 512)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, x: torch.Tensor, slot: torch.Tensor) -> torch.Tensor:
        x = torch.bmm(self.subject_mix[slot], x)
        b, c, t = x.shape
        tokens = self.patch_embed(x.reshape(b, c, t // self.patch, self.patch))
        tokens = (tokens + self.channel_pos + self.time_pos).flatten(1, 2)
        h = self.norm(self.encoder(torch.cat([self.subject_token[slot][:, None], tokens], dim=1))[:, 0])
        return F.normalize(self.head(h).float(), dim=-1)


class VisualEEGTransformer:
    """Trainer and inference wrapper supporting both PyTorch (.pt) and safetensors checkpoints."""

    def __init__(self, cfg: VisualTransformerConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        torch.manual_seed(cfg.seed)
        self.net = _VisualTransformerNet(cfg).to(device)

    def init_pretrained(self, ckpt_path: str | Path) -> None:
        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        _, unexpected = self.net.load_state_dict(state, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected checkpoint keys: {unexpected}")
        with torch.no_grad():
            slots = list(range(10, 16))
            self.net.subject_mix[slots] = torch.eye(self.cfg.n_channels, device=self.device)
            self.net.subject_token[slots] = self.net.subject_token[list(range(10))].mean(0)

    def load_pt(self, ckpt_path: str | Path) -> None:
        state = torch.load(str(ckpt_path), map_location=self.device, weights_only=True)
        self.net.load_state_dict(state, strict=True)
        self.net.eval()

    def fit(
        self,
        train_eeg_norm: Mapping[str, NDArray[np.float32]],
        train_ids: Mapping[str, NDArray[np.int64]],
        subjects: Sequence[str],
        clip_embeddings_np: NDArray[np.float32],
    ) -> dict[str, object]:
        cfg, dev = self.cfg, self.device
        targets = torch.as_tensor(clip_embeddings_np, dtype=torch.float32, device=dev)
        x_all = torch.as_tensor(np.concatenate([train_eeg_norm[s] for s in subjects]), device=dev)
        s_all = torch.as_tensor(
            np.concatenate([np.full(len(train_ids[s]), 10 + i) for i, s in enumerate(subjects)]),
            device=dev,
        ).long()
        vid = np.concatenate([train_ids[s] for s in subjects])
        unique_vids = np.unique(vid)
        inner = np.sort(np.random.default_rng(cfg.inner_seed).choice(
            unique_vids, int(round(cfg.inner_fraction * len(unique_vids))), replace=False,
        ))
        is_in = torch.as_tensor(np.isin(vid, inner), device=dev)
        y_all = torch.as_tensor(vid - 1, dtype=torch.long, device=dev)
        in_rows = torch.as_tensor(inner - 1, dtype=torch.long, device=dev)
        in_cand = F.normalize(targets[in_rows] - targets[in_rows].mean(0, keepdim=True), dim=-1)
        in_true = torch.as_tensor(np.searchsorted(inner, vid[is_in.cpu().numpy()]), device=dev)

        x_tr, s_tr, y_tr = x_all[~is_in], s_all[~is_in], y_all[~is_in]
        x_in, s_in = x_all[is_in], s_all[is_in]
        steps = math.ceil(len(x_tr) / cfg.batch)
        total, warm = cfg.max_epochs * steps, steps
        use_cuda = torch.device(dev).type == "cuda"
        opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr, weight_decay=cfg.wd, fused=use_cuda)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda k: min(1.0, (k + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(k, total) / total)),
        )
        gen = torch.Generator().manual_seed(cfg.seed)
        best, best_ep, best_state, wait = -math.inf, 0, None, 0
        for ep in range(1, cfg.max_epochs + 1):
            self.net.train()
            order = torch.randperm(len(x_tr), generator=gen).to(dev)
            for i in range(0, len(x_tr), cfg.batch):
                idx = order[i:i + cfg.batch]
                yi = y_tr[idx]
                if use_cuda:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        z = self.net(x_tr[idx], s_tr[idx])
                else:
                    z = self.net(x_tr[idx], s_tr[idx])
                logits = self.net.logit_scale.exp().clamp(max=100.0) * (z @ targets[yi].T)
                pos = (yi[:, None] == yi[None, :]).float()
                loss = 0.5 * (
                    (-(logits.log_softmax(1) * pos).sum(1) / pos.sum(1)).mean()
                    + (-(logits.log_softmax(0) * pos).sum(0) / pos.sum(0)).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
            zi = self._embed(x_in, s_in)
            sim = zi @ in_cand.T
            ranks = (sim > sim[torch.arange(len(sim), device=dev), in_true][:, None]).sum(1) + 1
            score = -float(ranks.float().mean())
            if score > best:
                best, best_ep, wait = score, ep, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                wait += 1
                if wait >= cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return {"best_score": best, "best_epoch": best_ep}

    @torch.no_grad()
    def _embed(self, x: torch.Tensor, slot: torch.Tensor, batch: int = 1024) -> torch.Tensor:
        self.net.eval()
        out = []
        use_cuda = torch.device(self.device).type == "cuda"
        for i in range(0, len(x), batch):
            if use_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out.append(self.net(x[i:i + batch], slot[i:i + batch]))
            else:
                out.append(self.net(x[i:i + batch], slot[i:i + batch]))
        return torch.cat(out)

    @torch.no_grad()
    def score(
        self,
        eeg_norm: NDArray[np.float32],
        slot_id: int,
        clip_embeddings_np: NDArray[np.float32],
        candidate_ids: NDArray[np.integer],
    ) -> NDArray[np.float64]:
        targets = torch.as_tensor(clip_embeddings_np, dtype=torch.float32, device=self.device)
        rows = torch.as_tensor(np.asarray(candidate_ids) - 1, dtype=torch.long, device=self.device)
        cand = F.normalize(targets[rows] - targets[rows].mean(0, keepdim=True), dim=-1)
        x = torch.as_tensor(np.asarray(eeg_norm, dtype=np.float32), device=self.device)
        s = torch.full((len(x),), slot_id, dtype=torch.long, device=self.device)
        return (self._embed(x, s) @ cand.T).double().cpu().numpy()

    def save_safetensors(self, path: str | Path) -> None:
        tensors = {k: v.detach().cpu().contiguous() for k, v in self.net.state_dict().items()}
        save_file(tensors, str(path), metadata={"config": json.dumps(asdict(self.cfg))})

    @classmethod
    def load_safetensors(cls, path: str | Path, device: str = "cuda") -> "VisualEEGTransformer":
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata()
        obj = cls(VisualTransformerConfig(**json.loads(meta["config"])), device=device)
        obj.net.load_state_dict(load_file(str(path), device=device))
        obj.net.eval()
        return obj
