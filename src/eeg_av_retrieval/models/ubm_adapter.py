"""Adapter for Meta FAIR facebook/universal-brain-base (requires [ubm] extra).

Supports:
1. Dual-form Ridge regression probes (LOOCV alpha selection) over frozen tokens/registers.
2. Attentive spatial+temporal contrastive pooling head over frozen tokens (UBMAttnHead).
3. Two-stage LP-FT end-to-end joint visual (CLIP) + audio (Whisper-small 6-patch) fine-tuning.
"""
from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..io import ALL_SUBJECTS, CHANNELS
from ..ranking import row_zscore
from ..stimulus import make_audio_6patch


def get_mni_positions() -> NDArray[np.float32]:
    """Return MNI305 3D electrode coordinates (17, 3) via the universal-brain processor."""
    import mne
    from universal_brain import load_processor

    info = mne.create_info(ch_names=list(CHANNELS), sfreq=500.0, ch_types="eeg")
    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(rng.normal(scale=1e-5, size=(len(CHANNELS), 500 * 40)), info, verbose=False)
    raw.set_montage("colin27_1020", verbose=False)
    proc = load_processor("base", device="eeg")
    inp = proc(raw, starts=[5.0], duration=3.0)
    return inp["channel_positions"][0].numpy().astype(np.float32)


def dual_ridge_predict(
    X_tr: NDArray,
    Y_tr: NDArray,
    X_va: NDArray,
    alphas: tuple[float, ...] = (1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6),
) -> NDArray[np.float64]:
    """Dual-form Ridge regression with exact LOOCV alpha selection via Gram eigendecomposition."""
    mu = X_tr.mean(0, keepdims=True)
    sd = X_tr.std(0, keepdims=True) + 1e-6
    Xt = (X_tr - mu) / sd
    Xv = (X_va - mu) / sd
    ymu = Y_tr.mean(0, keepdims=True)
    Yt = Y_tr - ymu
    evals, evecs = np.linalg.eigh(Xt @ Xt.T)
    evals = np.clip(evals, 0.0, None)
    QtY = evecs.T @ Yt
    best_err, best_a = math.inf, alphas[0]
    for a in alphas:
        filt = evals / (evals + a)
        h_diag = np.clip(np.sum((evecs ** 2) * filt[None, :], axis=1), 0.0, 1.0 - 1e-6)
        pred_tr = evecs @ (filt[:, None] * QtY)
        loocv = float(np.mean(((Yt - pred_tr) / (1.0 - h_diag)[:, None]) ** 2))
        if loocv < best_err:
            best_err, best_a = loocv, a
    alpha_coef = evecs @ (QtY / (evals + best_a)[:, None])
    return (Xv @ Xt.T) @ alpha_coef + ymu


def cosine_sim_centred(pred: NDArray, targets: NDArray, cand_ids: NDArray) -> NDArray[np.float64]:
    cand = targets[cand_ids - 1].astype(np.float64)
    cand = cand - cand.mean(0, keepdims=True)
    cand = cand / (np.linalg.norm(cand, axis=1, keepdims=True) + 1e-8)
    p = pred.astype(np.float64)
    p = p / (np.linalg.norm(p, axis=1, keepdims=True) + 1e-8)
    return p @ cand.T


class UBMAttnHead(nn.Module):
    """Per-subject spatial+temporal attentive pooling over universal-brain (17*6, 768) tokens."""

    def __init__(
        self,
        n_tokens: int = 102,
        d_in: int = 768,
        d_hid: int = 256,
        n_subj: int = 6,
        vis_dim: int = 512,
        aud_dim: int = 0,
        n_time: int = 6,
    ):
        super().__init__()
        self.n_time = n_time
        self.n_chans = n_tokens // n_time
        self.norm = nn.LayerNorm(d_in)
        self.proj = nn.Sequential(nn.Dropout(0.4), nn.Linear(d_in, d_hid), nn.GELU())
        self.subj_tok = nn.Parameter(torch.zeros(n_subj, d_hid))
        self.attn_vis = nn.Linear(d_hid, 1)
        self.vis_head = nn.Linear(d_hid, vis_dim)
        self.vis_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))
        self.aud_dim = aud_dim
        if aud_dim > 0:
            self.subj_chan_w = nn.Parameter(torch.zeros(n_subj, 1, self.n_chans))
            self.shared_chan_w = nn.Parameter(torch.ones(1, self.n_chans) / self.n_chans)
            self.aud_head = nn.Linear(d_hid, aud_dim)
            self.aud_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, tok: torch.Tensor, subj: torch.Tensor):
        h = self.proj(self.norm(tok))
        w = torch.softmax(self.attn_vis(h + self.subj_tok[subj][:, None]), dim=1)
        zv = F.normalize(self.vis_head((w * h).sum(dim=1)).float(), dim=-1)
        if self.aud_dim == 0:
            return zv
        ht = h.view(h.shape[0], self.n_chans, self.n_time, -1)
        cw = torch.softmax(self.shared_chan_w + self.subj_chan_w[subj], dim=-1)
        ha = torch.einsum("bkc,bctd->btd", cw, ht)
        za = self.aud_head(ha).float()
        za = (za - za.mean(dim=1, keepdim=True)) / (za.std(dim=1, keepdim=True) + 1e-6)
        za = za.flatten(1) / math.sqrt(za.shape[1] * za.shape[2])
        return zv, za


def _mp_infonce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pos = (y[:, None] == y[None, :]).float()
    le = -(logits.log_softmax(1) * pos).sum(1) / pos.sum(1)
    ls = -(logits.log_softmax(0) * pos).sum(0) / pos.sum(0)
    return 0.5 * (le.mean() + ls.mean())


def _flatten_audio_6patch(vf_raw: NDArray, fit_ids: NDArray, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    aud_6 = torch.as_tensor(make_audio_6patch(vf_raw, fit_ids), dtype=torch.float32, device=device)
    aud_flat = (aud_6 - aud_6.mean(dim=1, keepdim=True)) / (aud_6.std(dim=1, keepdim=True) + 1e-6)
    aud_flat = aud_flat.flatten(1) / math.sqrt(aud_flat.shape[1] * aud_flat.shape[2])
    return aud_6, aud_flat


def train_frozen_ubm_head(
    tok_trn: dict[str, NDArray],
    tok_tst: dict[str, NDArray],
    ids_all: dict[str, NDArray],
    fit_ids: NDArray,
    val_ids: NDArray | None,
    clip_raw: NDArray,
    vf_raw: NDArray,
    *,
    use_audio: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]] | None]:
    torch.manual_seed(seed)
    inner = np.sort(np.random.default_rng(0).choice(fit_ids, int(round(0.1 * len(fit_ids))), replace=False))
    vis_t = torch.as_tensor(clip_raw, dtype=torch.float32, device=device)
    aud_6, aud_flat = _flatten_audio_6patch(vf_raw, fit_ids, device)

    X_l, s_l, v_l, queries = [], [], [], {}
    for si, s in enumerate(ALL_SUBJECTS):
        ids = ids_all[s]
        fm = np.isin(ids, fit_ids)
        X_l.append(torch.as_tensor(tok_trn[s][fm], dtype=torch.float16, device=device))
        s_l.append(torch.full((int(fm.sum()),), si, device=device, dtype=torch.long))
        v_l.append(ids[fm])
        if val_ids is not None:
            vm = np.isin(ids, val_ids)
            queries[s] = (torch.as_tensor(tok_trn[s][vm], dtype=torch.float16, device=device), np.unique(ids[vm]), si)
        else:
            queries[s] = (torch.as_tensor(tok_tst[s], dtype=torch.float16, device=device), np.arange(1001, 1103, dtype=np.int64), si)

    X, S = torch.cat(X_l), torch.cat(s_l)
    vid = np.concatenate(v_l)
    Y = torch.as_tensor(vid - 1, dtype=torch.long, device=device)
    is_in = torch.as_tensor(np.isin(vid, inner), device=device)
    in_rows = torch.as_tensor(inner - 1, dtype=torch.long, device=device)
    in_vcand = F.normalize(vis_t[in_rows] - vis_t[in_rows].mean(0, keepdim=True), dim=-1)
    in_acand = aud_flat[in_rows] - aud_flat[in_rows].mean(0, keepdim=True)
    in_true = torch.as_tensor(np.searchsorted(inner, vid[is_in.cpu().numpy()]), device=device)

    model = UBMAttnHead(X.shape[1], X.shape[2], d_hid=256, n_subj=len(ALL_SUBJECTS), vis_dim=512,
                        aud_dim=aud_6.shape[-1] if use_audio else 0).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.05)
    batch, max_ep, patience = 256, 60, 10
    steps = math.ceil(int((~is_in).sum().item()) / batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_ep * steps)

    X_f, S_f, Y_f = X[~is_in], S[~is_in], Y[~is_in]
    gen = torch.Generator().manual_seed(seed)
    best, best_state, wait = -math.inf, None, 0
    for _ in range(max_ep):
        model.train()
        order = torch.randperm(len(X_f), generator=gen).to(device)
        for i in range(0, len(X_f), batch):
            idx = order[i:i + batch]
            yi = Y_f[idx]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(X_f[idx].float(), S_f[idx])
            if use_audio:
                zv, za = out
                loss = 0.5 * (
                    _mp_infonce(model.vis_scale.exp().clamp(max=100) * (zv @ vis_t[yi].T), yi)
                    + _mp_infonce(model.aud_scale.exp().clamp(max=100) * (za @ aud_flat[yi].T), yi)
                )
            else:
                loss = _mp_infonce(model.vis_scale.exp().clamp(max=100) * (out @ vis_t[yi].T), yi)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            out_i = model(X[is_in].float(), S[is_in])
            if use_audio:
                zv, za = out_i
                sm = torch.as_tensor(
                    0.5 * row_zscore((zv @ in_vcand.T).cpu().numpy())
                    + 0.5 * row_zscore((za @ in_acand.T).cpu().numpy()),
                    device=device,
                )
            else:
                sm = out_i @ in_vcand.T
            rk = (sm > sm[torch.arange(len(sm), device=device), in_true][:, None]).sum(1) + 1
            sc = -float(rk.float().mean())
        if sc > best:
            best, wait = sc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    vis_out: dict[str, NDArray[np.float64]] = {}
    aud_out: dict[str, NDArray[np.float64]] | None = {} if use_audio else None
    with torch.no_grad():
        for s, (xq, cands, si) in queries.items():
            rows = torch.as_tensor(cands - 1, dtype=torch.long, device=device)
            vcand = F.normalize(vis_t[rows] - vis_t[rows].mean(0, keepdim=True), dim=-1)
            sq = torch.full((len(xq),), si, device=device, dtype=torch.long)
            out = model(xq.float(), sq)
            if use_audio and aud_out is not None:
                zv, za = out
                acand = aud_flat[rows] - aud_flat[rows].mean(0, keepdim=True)
                vis_out[s] = (zv @ vcand.T).double().cpu().numpy()
                aud_out[s] = (za @ acand.T).double().cpu().numpy()
            else:
                vis_out[s] = (out @ vcand.T).double().cpu().numpy()
    return vis_out, aud_out


def train_lpft_ubm(
    x_trn: dict[str, NDArray],
    x_tst: dict[str, NDArray],
    ids_all: dict[str, NDArray],
    pos: NDArray,
    fit_ids: NDArray,
    val_ids: NDArray | None,
    clip_raw: NDArray,
    vf_raw: NDArray,
    *,
    seed: int = 0,
    warmup_epochs: int = 2,
    max_epochs: int = 10,
    patience: int = 3,
    batch: int = 64,
    lr_lp: float = 8e-4,
    lr_enc: float = 2e-5,
    lr_head: float = 3e-4,
    device: str = "cuda",
) -> tuple[dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]], dict[str, NDArray[np.float64]], dict]:
    """Two-stage LP-FT fine-tuning of Meta facebook/universal-brain-base."""
    from universal_brain import load_encoder

    torch.manual_seed(seed)
    inner = np.sort(np.random.default_rng(0).choice(fit_ids, int(round(0.1 * len(fit_ids))), replace=False))
    vis_t = torch.as_tensor(clip_raw, dtype=torch.float32, device=device)
    aud_6, aud_flat = _flatten_audio_6patch(vf_raw, fit_ids, device)
    pos_t = torch.as_tensor(pos, dtype=torch.float32, device=device)

    encoder = load_encoder("base", device="eeg", progress=False).to(device)
    head = UBMAttnHead(17 * 6, 768, d_hid=256, n_subj=len(ALL_SUBJECTS), vis_dim=512, aud_dim=aud_6.shape[-1]).to(device)

    X_l, s_l, v_l, queries = [], [], [], {}
    for si, s in enumerate(ALL_SUBJECTS):
        ids = ids_all[s]
        fm = np.isin(ids, fit_ids)
        X_l.append(torch.as_tensor(x_trn[s][fm], dtype=torch.float32))
        s_l.append(torch.full((int(fm.sum()),), si, dtype=torch.long))
        v_l.append(ids[fm])
        if val_ids is not None:
            vm = np.isin(ids, val_ids)
            queries[s] = (torch.as_tensor(x_trn[s][vm], dtype=torch.float32), np.unique(ids[vm]), si)
        else:
            queries[s] = (torch.as_tensor(x_tst[s], dtype=torch.float32), np.arange(1001, 1103, dtype=np.int64), si)

    X, S = torch.cat(X_l), torch.cat(s_l)
    vid = np.concatenate(v_l)
    Y = torch.as_tensor(vid - 1, dtype=torch.long)
    is_in = np.isin(vid, inner)
    in_rows = torch.as_tensor(inner - 1, dtype=torch.long, device=device)
    in_vcand = F.normalize(vis_t[in_rows] - vis_t[in_rows].mean(0, keepdim=True), dim=-1)
    in_acand = aud_flat[in_rows] - aud_flat[in_rows].mean(0, keepdim=True)
    in_true = torch.as_tensor(np.searchsorted(inner, vid[is_in]), device=device)

    X_tr, S_tr, Y_tr = X[~is_in], S[~is_in], Y[~is_in]
    X_in, S_in = X[is_in], S[is_in]
    gen = torch.Generator().manual_seed(seed)

    def _run_eval(xe: torch.Tensor, se: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        encoder.eval()
        head.eval()
        zvs, zas = [], []
        with torch.no_grad():
            for i in range(0, len(xe), 128):
                xb = xe[i:i + 128].to(device)
                sb = se[i:i + 128].to(device)
                pb = pos_t[None].expand(len(xb), -1, -1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tk = encoder(x=xb, channel_positions=pb)
                    zv, za = head(tk, sb)
                zvs.append(zv.float())
                zas.append(za.float())
        return torch.cat(zvs), torch.cat(zas)

    # Stage 1: Linear probe warmup (backbone frozen)
    for p in encoder.parameters():
        p.requires_grad_(False)
    opt_lp = torch.optim.AdamW(head.parameters(), lr=lr_lp, weight_decay=0.05)
    for _ in range(warmup_epochs):
        encoder.eval()
        head.train()
        order = torch.randperm(len(X_tr), generator=gen)
        for i in range(0, len(X_tr), batch):
            idx = order[i:i + batch]
            xb, sb, yi = X_tr[idx].to(device), S_tr[idx].to(device), Y_tr[idx].to(device)
            pb = pos_t[None].expand(len(xb), -1, -1)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                tk = encoder(x=xb, channel_positions=pb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                zv, za = head(tk, sb)
            loss = 0.5 * (
                _mp_infonce(head.vis_scale.exp().clamp(max=100) * (zv @ vis_t[yi].T), yi)
                + _mp_infonce(head.aud_scale.exp().clamp(max=100) * (za @ aud_flat[yi].T), yi)
            )
            opt_lp.zero_grad(set_to_none=True)
            loss.backward()
            opt_lp.step()

    # Stage 2: Full end-to-end LP-FT with differential learning rates
    for p in encoder.parameters():
        p.requires_grad_(True)
    opt = torch.optim.AdamW([
        {"params": encoder.parameters(), "lr": lr_enc, "weight_decay": 0.05},
        {"params": head.parameters(), "lr": lr_head, "weight_decay": 0.05},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs * math.ceil(len(X_tr) / batch))
    best, best_enc, best_head, wait = -math.inf, None, None, 0
    for _ in range(max_epochs):
        encoder.train()
        head.train()
        order = torch.randperm(len(X_tr), generator=gen)
        for i in range(0, len(X_tr), batch):
            idx = order[i:i + batch]
            xb, sb, yi = X_tr[idx].to(device), S_tr[idx].to(device), Y_tr[idx].to(device)
            pb = pos_t[None].expand(len(xb), -1, -1)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                tk = encoder(x=xb, channel_positions=pb)
                zv, za = head(tk, sb)
            loss = 0.5 * (
                _mp_infonce(head.vis_scale.exp().clamp(max=100) * (zv @ vis_t[yi].T), yi)
                + _mp_infonce(head.aud_scale.exp().clamp(max=100) * (za @ aud_flat[yi].T), yi)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            sched.step()
        zvi, zai = _run_eval(X_in, S_in)
        sm = torch.as_tensor(
            0.5 * row_zscore((zvi @ in_vcand.T).cpu().numpy())
            + 0.5 * row_zscore((zai @ in_acand.T).cpu().numpy()),
            device=device,
        )
        rk = (sm > sm[torch.arange(len(sm), device=device), in_true][:, None]).sum(1) + 1
        sc = -float(rk.float().mean())
        if sc > best:
            best, wait = sc, 0
            best_enc = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
            best_head = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break

    encoder.load_state_dict({k: v.to(device) for k, v in best_enc.items()})
    head.load_state_dict({k: v.to(device) for k, v in best_head.items()})
    vis_out, aud_out, joint_out = {}, {}, {}
    for s, (xq, cands, si) in queries.items():
        rows = torch.as_tensor(cands - 1, dtype=torch.long, device=device)
        vcand = F.normalize(vis_t[rows] - vis_t[rows].mean(0, keepdim=True), dim=-1)
        acand = aud_flat[rows] - aud_flat[rows].mean(0, keepdim=True)
        zq_v, zq_a = _run_eval(xq, torch.full((len(xq),), si, dtype=torch.long))
        sv = (zq_v @ vcand.T).double().cpu().numpy()
        sa = (zq_a @ acand.T).double().cpu().numpy()
        vis_out[s], aud_out[s] = sv, sa
        joint_out[s] = 0.5 * row_zscore(sv) + 0.5 * row_zscore(sa)
    state = {"encoder": best_enc, "head": best_head, "best_inner_score": best}
    return vis_out, aud_out, joint_out, state
