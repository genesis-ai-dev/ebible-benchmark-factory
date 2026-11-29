"""RelationalGeometryTransformer (RGT): 100% Script-Blind Cross-View Multi-Task Transformer.

Zero raw text tokens. Zero pretrained weights. Zero exact lookup.
Fuses multi-scale 48x8 relational anchor tensors with 483 language-calibrated
universal features via Pre-LN Transformer + Residual SwiGLU + Cross-View Attention,
trained multi-task on Gold-Corruption-V3 (6-class + aux binary) and QE-SYNTH (chrF++).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import RobustScaler, StandardScaler


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FeaturePreprocessor:
    """Leak-free tabular feature scaler: clean -> RobustScaler -> clip -> StandardScaler -> clip."""

    def __init__(self, clip_val: float = 10.0):
        self.clip_val = float(clip_val)
        self.rscaler = RobustScaler(quantile_range=(5.0, 95.0))
        self.sscaler = StandardScaler()
        self.fitted = False

    def _clean(self, X: np.ndarray) -> np.ndarray:
        return np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=15.0, neginf=-15.0)

    def fit(self, X: np.ndarray) -> "FeaturePreprocessor":
        Xc = self._clean(X)
        Xr = self.rscaler.fit_transform(Xc)
        Xr = np.clip(Xr, -self.clip_val, self.clip_val)
        self.sscaler.fit(Xr)
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.fitted, "FeaturePreprocessor must be fitted before transform"
        Xc = self._clean(X)
        Xr = np.clip(self.rscaler.transform(Xc), -self.clip_val, self.clip_val)
        Xs = np.clip(self.sscaler.transform(Xr), -self.clip_val, self.clip_val)
        return np.nan_to_num(Xs.astype(np.float32), nan=0.0, posinf=self.clip_val, neginf=-self.clip_val)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def state_dict(self) -> dict[str, Any]:
        return {
            "clip_val": self.clip_val,
            "r_center": self.rscaler.center_.astype(np.float32),
            "r_scale": self.rscaler.scale_.astype(np.float32),
            "s_mean": self.sscaler.mean_.astype(np.float32),
            "s_scale": self.sscaler.scale_.astype(np.float32),
        }

    @classmethod
    def from_state_dict(cls, sd: dict[str, Any]) -> "FeaturePreprocessor":
        obj = cls(clip_val=sd["clip_val"])
        obj.rscaler.center_ = sd["r_center"].astype(np.float64)
        obj.rscaler.scale_ = sd["r_scale"].astype(np.float64)
        obj.sscaler.mean_ = sd["s_mean"].astype(np.float64)
        obj.sscaler.scale_ = sd["s_scale"].astype(np.float64)
        obj.fitted = True
        return obj


def augment_rel_tensors(rel: np.ndarray) -> np.ndarray:
    """Per-sample deterministic scale-free augmentation of (N, 48, 8) relational tensors -> (N, 48, 33).

    Strictly per-sample (ZERO cross-sample or cross-language leakage):
      - 8 raw clipped channels: [sim_s, sim_t, wsim_s, wsim_t, ssim_s, ssim_t, d_log_len, d_log_comp]
      - 8 per-sample z-normalized channels across the 48 anchors
      - 8 per-sample normalized rank [-1, 1] channels across the 48 anchors
      - 9 source-vs-target discrepancy channels (raw diff, abs diff, z-diff for char/word/skip)
    """
    raw = np.nan_to_num(rel.astype(np.float32), nan=0.0, posinf=10.0, neginf=-10.0)
    raw = np.clip(raw, -10.0, 10.0)
    N, A, C = raw.shape
    assert A == 48 and C == 8, f"Expected (N, 48, 8), got {raw.shape}"

    mean = raw.mean(axis=1, keepdims=True)
    std = raw.std(axis=1, keepdims=True) + 1e-5
    znorm = np.clip((raw - mean) / std, -6.0, 6.0)

    order = np.argsort(raw, axis=1)
    ranks = np.empty_like(order, dtype=np.float32)
    idx_n = np.arange(N)[:, None, None]
    idx_c = np.arange(C)[None, None, :]
    ranks[idx_n, order, idx_c] = np.arange(A, dtype=np.float32)[None, :, None] / float(A - 1)
    ranks = 2.0 * ranks - 1.0

    d_char = raw[:, :, 0:1] - raw[:, :, 1:2]
    d_word = raw[:, :, 2:3] - raw[:, :, 3:4]
    d_skip = raw[:, :, 4:5] - raw[:, :, 5:6]
    zd_char = znorm[:, :, 0:1] - znorm[:, :, 1:2]
    zd_word = znorm[:, :, 2:3] - znorm[:, :, 3:4]
    zd_skip = znorm[:, :, 4:5] - znorm[:, :, 5:6]

    out = np.concatenate(
        [
            raw,
            znorm,
            ranks,
            d_char, np.abs(d_char),
            d_word, np.abs(d_word),
            d_skip, np.abs(d_skip),
            zd_char, zd_word, zd_skip,
        ],
        axis=-1,
    )
    return out.astype(np.float32)


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.28):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.fc1(h).chunk(2, dim=-1)
        h = F.silu(u) * v
        h = self.drop(h)
        h = self.fc2(h)
        return x + self.drop(h)


class MultiQueryAttnPool(nn.Module):
    def __init__(self, dim: int, n_queries: int = 4, n_heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, n_queries, dim) * 0.02)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.proj = nn.Sequential(
            nn.Linear(n_queries * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)
        q = self.queries.expand(B, -1, -1)
        kv = self.norm_kv(x)
        out, _ = self.attn(q, kv, kv, need_weights=False)
        return self.proj(out.reshape(B, -1))


class RelationalGeometryTransformer(nn.Module):
    """Cross-View Relational-Geometry Transformer (100% Script-Blind).

    Modes:
      - "full": Anchor Relational Branch + Calibrated Feature Branch + Cross-View Attention Fusion
      - "anchor_only": Anchor Relational Branch ONLY (zero tabular features, ablation)
    """

    def __init__(
        self,
        feat_dim: int = 483,
        rel_in_dim: int = 33,
        d_rel: int = 128,
        nhead_rel: int = 4,
        num_rel_layers: int = 3,
        ff_rel: int = 256,
        rel_dropout: float = 0.15,
        d_feat: int = 256,
        num_feat_blocks: int = 3,
        feat_dropout: float = 0.28,
        input_feat_dropout: float = 0.10,
        input_noise_std: float = 0.05,
        mode: str = "full",
    ):
        super().__init__()
        assert mode in ("full", "anchor_only")
        self.mode = mode
        self.feat_dim = feat_dim
        self.input_feat_dropout = input_feat_dropout
        self.input_noise_std = input_noise_std

        # 1. Anchor Relational Branch
        self.rel_proj = nn.Sequential(
            nn.Linear(rel_in_dim, d_rel),
            nn.LayerNorm(d_rel),
            nn.GELU(),
        )
        self.role_emb = nn.Embedding(3, d_rel)
        self.rank_emb = nn.Embedding(16, d_rel)
        role_ids = torch.cat([torch.zeros(16), torch.ones(16), torch.full((16,), 2)]).long()
        rank_ids = torch.arange(16).repeat(3).long()
        self.register_buffer("role_ids", role_ids, persistent=False)
        self.register_buffer("rank_ids", rank_ids, persistent=False)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_rel,
            nhead=nhead_rel,
            dim_feedforward=ff_rel,
            dropout=rel_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.rel_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_rel_layers, enable_nested_tensor=False)
        self.rel_norm = nn.LayerNorm(d_rel)
        self.rel_attn_pool = MultiQueryAttnPool(d_rel, n_queries=4, n_heads=nhead_rel, dropout=rel_dropout)
        self.role_pool_proj = nn.Sequential(
            nn.Linear(d_rel * 3, d_rel),
            nn.LayerNorm(d_rel),
            nn.GELU(),
        )

        if mode == "full":
            # 2. Calibrated Feature Branch
            self.feat_in = nn.Sequential(
                nn.Linear(feat_dim, d_feat),
                nn.LayerNorm(d_feat),
                nn.GELU(),
                nn.Dropout(feat_dropout * 0.5),
            )
            self.feat_blocks = nn.ModuleList(
                [SwiGLUBlock(d_feat, d_feat * 2, dropout=feat_dropout) for _ in range(num_feat_blocks)]
            )
            self.feat_norm = nn.LayerNorm(d_feat)

            # 3. Cross-View Attention Fusion
            self.n_xqueries = 4
            self.xquery_proj = nn.Sequential(
                nn.Linear(d_feat, self.n_xqueries * d_rel),
                nn.LayerNorm(self.n_xqueries * d_rel),
            )
            self.cross_attn = nn.MultiheadAttention(d_rel, nhead_rel, dropout=rel_dropout, batch_first=True)
            self.cross_norm = nn.LayerNorm(d_rel)
            self.cross_ffn = nn.Sequential(
                nn.Linear(d_rel, ff_rel),
                nn.GELU(),
                nn.Dropout(rel_dropout),
                nn.Linear(ff_rel, d_rel),
            )
            self.cross_out_proj = nn.Sequential(
                nn.Linear(self.n_xqueries * d_rel, d_rel),
                nn.LayerNorm(d_rel),
                nn.GELU(),
            )

            fused_in = d_feat + d_rel + d_rel + d_rel
            self.fusion = nn.Sequential(
                nn.Linear(fused_in, d_feat),
                nn.LayerNorm(d_feat),
                nn.GELU(),
                nn.Dropout(0.20),
                SwiGLUBlock(d_feat, d_feat, dropout=0.20),
                nn.LayerNorm(d_feat),
            )
            head_dim = d_feat
        else:
            self.fusion = nn.Sequential(
                nn.Linear(d_rel * 2, d_rel),
                nn.LayerNorm(d_rel),
                nn.GELU(),
                nn.Dropout(0.15),
            )
            head_dim = d_rel

        # 4. Multi-Task Heads
        self.head_mc = nn.Linear(head_dim, 6)
        self.head_bin = nn.Linear(head_dim, 1)
        self.head_qe = nn.Linear(head_dim, 1)

    def forward(self, rel_aug: torch.Tensor, x_feat: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = rel_aug.size(0)
        h_rel = self.rel_proj(rel_aug) + self.role_emb(self.role_ids).unsqueeze(0) + self.rank_emb(self.rank_ids).unsqueeze(0)
        h_rel = self.rel_norm(self.rel_encoder(h_rel))
        rel_attn_repr = self.rel_attn_pool(h_rel)
        role_means = torch.cat(
            [h_rel[:, 0:16].mean(dim=1), h_rel[:, 16:32].mean(dim=1), h_rel[:, 32:48].mean(dim=1)],
            dim=-1,
        )
        rel_role_repr = self.role_pool_proj(role_means)

        if self.mode == "full":
            assert x_feat is not None
            xf = x_feat
            if self.training:
                if self.input_noise_std > 0.0:
                    xf = xf + torch.randn_like(xf) * self.input_noise_std
                if self.input_feat_dropout > 0.0:
                    keep = (torch.rand_like(xf) > self.input_feat_dropout).float()
                    xf = xf * keep / (1.0 - self.input_feat_dropout)
            h_feat = self.feat_in(xf)
            for blk in self.feat_blocks:
                h_feat = blk(h_feat)
            h_feat = self.feat_norm(h_feat)

            xq = self.xquery_proj(h_feat).view(B, self.n_xqueries, -1)
            ca_out, _ = self.cross_attn(xq, h_rel, h_rel, need_weights=False)
            xq = xq + ca_out
            xq = xq + self.cross_ffn(self.cross_norm(xq))
            cross_repr = self.cross_out_proj(xq.reshape(B, -1))

            fused = self.fusion(torch.cat([h_feat, cross_repr, rel_attn_repr, rel_role_repr], dim=-1))
        else:
            fused = self.fusion(torch.cat([rel_attn_repr, rel_role_repr], dim=-1))

        logits_mc = self.head_mc(fused)
        logit_bin = self.head_bin(fused).squeeze(-1)
        pred_qe = torch.sigmoid(self.head_qe(fused).squeeze(-1))
        return logits_mc, logit_bin, pred_qe


def _qe_multitask_loss(pred: torch.Tensor, target: torch.Tensor, lang_ids: torch.Tensor) -> torch.Tensor:
    """Huber + Pairwise Ranking Margin + Pearson-proxy loss for QE-SYNTH (target in [0, 1])."""
    huber = F.smooth_l1_loss(pred, target, beta=0.05)

    B = pred.size(0)
    perm = torch.randperm(B, device=pred.device)
    dy = target - target[perm]
    dp = pred - pred[perm]
    valid = dy.abs() > 0.02
    same_lang = (lang_ids == lang_ids[perm])
    if valid.any():
        sgn = torch.sign(dy[valid])
        pair_w = torch.where(same_lang[valid], 2.0, 1.0)
        rank_loss = (pair_w * F.softplus(-12.0 * sgn * dp[valid])).mean()
    else:
        rank_loss = pred.new_tensor(0.0)

    p0 = pred - pred.mean()
    t0 = target - target.mean()
    corr = (p0 * t0).sum() / (torch.sqrt((p0 * p0).sum() * (t0 * t0).sum() + 1e-8))
    corr_loss = 1.0 - corr

    return huber + 0.25 * rank_loss + 0.15 * corr_loss


@dataclass
class RGTTrainConfig:
    epochs: int = 24
    swa_epochs: int = 6
    batch_size: int = 256
    qe_batch_size: int = 384
    lr: float = 1.2e-3
    min_lr: float = 1e-5
    weight_decay: float = 3e-2
    label_smoothing: float = 0.02
    bin_loss_weight: float = 0.45
    qe_loss_weight: float = 1.0
    grad_clip: float = 1.0
    mode: str = "full"
    d_rel: int = 128
    d_feat: int = 256
    num_rel_layers: int = 3
    num_feat_blocks: int = 3
    rel_dropout: float = 0.15
    feat_dropout: float = 0.28
    input_feat_dropout: float = 0.10
    input_noise_std: float = 0.05
    use_bf16: bool = True


def train_single_rgt(
    rel_v3: np.ndarray,
    X_v3: np.ndarray,
    y_mc_v3: np.ndarray,
    y_bin_v3: np.ndarray,
    w_v3: np.ndarray,
    rel_qe: np.ndarray | None,
    X_qe: np.ndarray | None,
    chrf_qe: np.ndarray | None,
    langs_qe: np.ndarray | None,
    cfg: RGTTrainConfig,
    seed: int = 42,
    device: str = "cuda",
) -> tuple[RelationalGeometryTransformer, FeaturePreprocessor]:
    """Train one multi-task RGT seed strictly on provided training-fold arrays (with SWA over final epochs)."""
    set_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    amp_enabled = cfg.use_bf16 and dev.type == "cuda"

    prep = FeaturePreprocessor(clip_val=10.0)
    if X_qe is not None and len(X_qe) > 0:
        prep.fit(np.concatenate([X_v3, X_qe], axis=0))
        X_qe_s = prep.transform(X_qe)
    else:
        prep.fit(X_v3)
        X_qe_s = None
    X_v3_s = prep.transform(X_v3)

    t_rel_v3 = torch.from_numpy(rel_v3).to(dev)
    t_x_v3 = torch.from_numpy(X_v3_s).to(dev)
    t_ymc = torch.from_numpy(y_mc_v3.astype(np.int64)).to(dev)
    t_ybin = torch.from_numpy(y_bin_v3.astype(np.float32)).to(dev)
    t_w = torch.from_numpy(w_v3.astype(np.float32)).to(dev)

    use_qe = rel_qe is not None and chrf_qe is not None and len(chrf_qe) > 0
    if use_qe:
        t_rel_qe = torch.from_numpy(rel_qe).to(dev)
        t_x_qe = torch.from_numpy(X_qe_s).to(dev)
        t_chrf = torch.from_numpy(np.clip(chrf_qe.astype(np.float32) / 100.0, 0.0, 1.0)).to(dev)
        uniq_l = {l: i for i, l in enumerate(sorted(set(langs_qe)))}
        t_lqe = torch.tensor([uniq_l[l] for l in langs_qe], dtype=torch.long, device=dev)

    model = RelationalGeometryTransformer(
        feat_dim=X_v3.shape[1],
        rel_in_dim=rel_v3.shape[2],
        d_rel=cfg.d_rel,
        num_rel_layers=cfg.num_rel_layers,
        rel_dropout=cfg.rel_dropout,
        d_feat=cfg.d_feat,
        num_feat_blocks=cfg.num_feat_blocks,
        feat_dropout=cfg.feat_dropout,
        input_feat_dropout=cfg.input_feat_dropout,
        input_noise_std=cfg.input_noise_std,
        mode=cfg.mode,
    ).to(dev)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    n_v3 = len(y_mc_v3)
    n_qe = len(chrf_qe) if use_qe else 0
    bs = cfg.batch_size
    qbs = cfg.qe_batch_size
    steps_per_epoch = max(1, math.ceil(n_v3 / bs))
    total_steps = cfg.epochs * steps_per_epoch
    warmup_steps = min(3 * steps_per_epoch, total_steps // 5)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
        return (cfg.min_lr / cfg.lr) + (1.0 - cfg.min_lr / cfg.lr) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    swa_start = max(1, cfg.epochs - cfg.swa_epochs)

    for epoch in range(cfg.epochs):
        model.train()
        perm_v3 = torch.randperm(n_v3, device=dev)
        if use_qe:
            perm_qe = torch.randperm(n_qe, device=dev)
            qe_ptr = 0

        for step in range(steps_per_epoch):
            idx = perm_v3[step * bs : (step + 1) * bs]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                logits_mc, logit_bin, _ = model(t_rel_v3[idx], t_x_v3[idx] if cfg.mode == "full" else None)
                ce_vec = F.cross_entropy(logits_mc.float(), t_ymc[idx], reduction="none", label_smoothing=cfg.label_smoothing)
                loss_mc = (ce_vec * t_w[idx]).sum() / (t_w[idx].sum() + 1e-8)

                bce_vec = F.binary_cross_entropy_with_logits(logit_bin.float(), t_ybin[idx], reduction="none")
                loss_bin = (bce_vec * t_w[idx]).sum() / (t_w[idx].sum() + 1e-8)

                loss = loss_mc + cfg.bin_loss_weight * loss_bin

                if use_qe:
                    if qe_ptr + qbs > n_qe:
                        perm_qe = torch.randperm(n_qe, device=dev)
                        qe_ptr = 0
                    qidx = perm_qe[qe_ptr : qe_ptr + qbs]
                    qe_ptr += qbs
                    _, _, pred_qe = model(t_rel_qe[qidx], t_x_qe[qidx] if cfg.mode == "full" else None)
                    loss_qe = _qe_multitask_loss(pred_qe.float(), t_chrf[qidx], t_lqe[qidx])
                    loss = loss + cfg.qe_loss_weight * loss_qe

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()

        if epoch >= swa_start:
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k].add_(v.detach())
                swa_count += 1

    if swa_state is not None and swa_count > 0:
        for k in swa_state:
            if swa_state[k].is_floating_point():
                swa_state[k].div_(float(swa_count))
        model.load_state_dict(swa_state)

    model.eval()
    return model, prep


@torch.no_grad()
def predict_single_rgt(
    model: RelationalGeometryTransformer,
    prep: FeaturePreprocessor,
    rel_aug: np.ndarray,
    X: np.ndarray,
    batch_size: int = 1024,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    model.eval().to(dev)
    Xs = prep.transform(X) if model.mode == "full" else None

    N = len(rel_aug)
    probs_mc = np.zeros((N, 6), dtype=np.float32)
    probs_bin = np.zeros(N, dtype=np.float32)
    preds_qe = np.zeros(N, dtype=np.float32)

    for i in range(0, N, batch_size):
        j = min(N, i + batch_size)
        br = torch.from_numpy(rel_aug[i:j]).to(dev)
        bx = torch.from_numpy(Xs[i:j]).to(dev) if Xs is not None else None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            lmc, lbin, pqe = model(br, bx)
        probs_mc[i:j] = F.softmax(lmc.float(), dim=-1).cpu().numpy()
        probs_bin[i:j] = torch.sigmoid(lbin.float()).cpu().numpy()
        preds_qe[i:j] = (pqe.float().cpu().numpy() * 100.0)

    return probs_mc, probs_bin, preds_qe


def train_and_predict_rgt_bag(
    rel_v3_tr: np.ndarray,
    X_v3_tr: np.ndarray,
    y_mc_tr: np.ndarray,
    y_bin_tr: np.ndarray,
    w_tr: np.ndarray,
    rel_qe_tr: np.ndarray | None,
    X_qe_tr: np.ndarray | None,
    chrf_qe_tr: np.ndarray | None,
    langs_qe_tr: np.ndarray | None,
    eval_sets: list[tuple[np.ndarray, np.ndarray]],
    cfg: RGTTrainConfig,
    seeds: tuple[int, ...] = (42, 137, 2026),
    device: str = "cuda",
    return_models: bool = False,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], list[tuple[dict[str, Any], dict[str, Any]]] | None]:
    """Train a multi-seed RGT bag and average predictions across seeds for each eval set."""
    agg = [
        (
            np.zeros((len(r), 6), dtype=np.float64),
            np.zeros(len(r), dtype=np.float64),
            np.zeros(len(r), dtype=np.float64),
        )
        for r, _ in eval_sets
    ]
    saved = [] if return_models else None

    for sd in seeds:
        model, prep = train_single_rgt(
            rel_v3_tr, X_v3_tr, y_mc_tr, y_bin_tr, w_tr,
            rel_qe_tr, X_qe_tr, chrf_qe_tr, langs_qe_tr,
            cfg=cfg, seed=sd, device=device,
        )
        for k, (r_ev, x_ev) in enumerate(eval_sets):
            pmc, pbin, pqe = predict_single_rgt(model, prep, r_ev, x_ev, device=device)
            agg[k] = (agg[k][0] + pmc, agg[k][1] + pbin, agg[k][2] + pqe)
        if return_models and saved is not None:
            saved.append(({k: v.cpu() for k, v in model.state_dict().items()}, prep.state_dict()))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    n_s = float(len(seeds))
    out = [(a / n_s, b / n_s, c / n_s) for a, b, c in agg]
    return out, saved
