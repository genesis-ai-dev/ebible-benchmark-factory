"""Track 2: Zero-pretraining, 100% universal per-language neural corpus models.

Implements:
  - Per-language ByteLevel BPE tokenizer (Rust `tokenizers`, zero UNKs, script-agnostic)
  - FastTransformerBlock using native PyTorch 2.x F.scaled_dot_product_attention (bf16)
  - Model A (`CorpusMLM`): 3-layer Pre-LN Transformer MLM + RTD + Self-Supervised Gap-Deletion Head
      * Exact batched token-level & word-level PLL
      * BPE fertility ratios (per word & per char)
      * Batched Neural Missing-Word Gap-Infill Probe (`nlm_gap_infill_*`, incl. unigram-PMI normalized)
      * Single-pass Replaced-Token-Detection (`nlm_rtd_*`) & Deletion-Boundary Detection (`nlm_del_*`)
  - Model B (`CorpusCLIP`): 2-layer Transformer Dual-Encoder (InfoNCE + Self-Supervised Hard Negatives)
      * Cross-lingual cosine, forward/reverse margin, CSLS, log-ranks
      * Dense continuous Forward/Reverse RSA in learned embedding space
      * Batched Target-Side Leave-One-Token-Out Intruder Probe (`clip_loto_*`)
      * Cached Source-Side Leave-One-Token-Out Omission Probe (`clip_src_loto_*`)
  - Strictly out-of-fold calibration (`cal_set` of 200 verses held out from `corpus`)
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["[PAD]", "[BOS]", "[EOS]", "[MASK]", "[UNK]"]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
MASK_ID = 3
UNK_ID = 4

WORD_RE = re.compile(r"\S+")


def set_seed(seed: int = 20261127) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_bpe_tokenizer(texts: list[str], vocab_size: int) -> Tokenizer:
    tok = Tokenizer(models.BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


def encode_batch_to_tensor(
    tok: Tokenizer,
    texts: list[str],
    max_len: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode texts into padded [BOS, ...tokens..., EOS] tensor (N, max_len) + lengths."""
    encs = tok.encode_batch(texts)
    n = len(texts)
    ids_np = np.full((n, max_len), PAD_ID, dtype=np.int64)
    lens_np = np.zeros(n, dtype=np.int64)
    max_content = max_len - 2
    for i, enc in enumerate(encs):
        ids = enc.ids[:max_content]
        L = len(ids)
        ids_np[i, 0] = BOS_ID
        if L > 0:
            ids_np[i, 1 : 1 + L] = ids
        ids_np[i, 1 + L] = EOS_ID
        lens_np[i] = L + 2
    return torch.from_numpy(ids_np), torch.from_numpy(lens_np)


def _make_length_bucketed_batches(
    lens_np: np.ndarray, batch_size: int, rng: np.random.Generator, max_len: int = 128
) -> list[tuple[np.ndarray, int]]:
    """Create shuffled length-bucketed batches on CPU (eliminates per-step CUDA syncs & cuts padding)."""
    n = len(lens_np)
    noisy_lens = lens_np + rng.uniform(-6.0, 6.0, size=n)
    order = np.argsort(noisy_lens)
    batches: list[tuple[np.ndarray, int]] = []
    for st in range(0, n, batch_size):
        b = order[st : st + batch_size]
        if len(b) < 4:
            continue
        max_l = min(max_len, ((int(lens_np[b].max()) + 7) // 8) * 8)
        batches.append((b, max_l))
    rng.shuffle(batches)
    return batches


class FastTransformerBlock(nn.Module):
    """Pre-LN Transformer block using native PyTorch F.scaled_dot_product_attention."""

    def __init__(self, d_model: int = 192, nhead: int = 4, dim_ff: int = 512, dropout: float = 0.1) -> None:
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.drop = dropout
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, dim_ff)
        self.fc2 = nn.Linear(dim_ff, d_model)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.nhead, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.drop if self.training else 0.0
        )
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + F.dropout(self.out_proj(a), p=self.drop, training=self.training)
        m = self.fc2(F.dropout(F.gelu(self.fc1(self.ln2(x))), p=self.drop, training=self.training))
        return x + F.dropout(m, p=self.drop, training=self.training)


# =============================================================================
# Model A: CorpusMLM (3-layer Fast Pre-LN Transformer + Tied MLM + RTD + Gap-Del)
# =============================================================================


class CorpusMLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 3,
        dim_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_ln = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))
        self.rtd_head = nn.Linear(d_model, 1)
        self.del_head = nn.Linear(d_model, 1)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.emb_drop(self.emb_ln(self.tok_emb(x) + self.pos_emb(pos)))
        # SDPA bool mask: True = attend, False = mask out; shape (B, 1, 1, T)
        attn_mask = (x != PAD_ID)[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)
        return self.final_ln(h)

    def lm_logits(self, h: torch.Tensor) -> torch.Tensor:
        return F.linear(h, self.tok_emb.weight, self.lm_bias)


def _build_deleted_batch(x: torch.Tensor, lens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T = x.shape
    device = x.device
    ar = torch.arange(T, device=device).unsqueeze(0)

    can_del = (lens >= 8) & (torch.rand(B, device=device) < 0.50)
    span_len = torch.randint(1, 4, (B,), device=device)
    max_start = (lens - 2 - span_len).clamp(min=2)
    start_pos = 2 + (torch.rand(B, device=device) * (max_start - 1).float()).long()
    eff_span = torch.where(can_del, span_len, torch.zeros_like(span_len))

    shift = (ar >= start_pos.unsqueeze(1)).long() * eff_span.unsqueeze(1)
    src_idx = ar + shift
    in_bounds = src_idx < T
    x_del = torch.where(in_bounds, torch.gather(x, 1, src_idx.clamp(max=T - 1)), torch.full_like(x, PAD_ID))

    del_targets = ((ar == start_pos.unsqueeze(1)) | (ar == (start_pos - 1).unsqueeze(1))) & can_del.unsqueeze(1)
    del_valid = (x_del != PAD_ID) & (x_del != BOS_ID) & (x_del != EOS_ID)
    return x_del, del_targets.float(), del_valid


def train_corpus_mlm(
    train_texts: list[str],
    tok: Tokenizer,
    device: torch.device,
    max_len: int = 128,
    seed: int = 20261127,
) -> tuple[CorpusMLM, torch.Tensor, dict[str, float]]:
    set_seed(seed)
    t0 = time.time()
    vocab_size = tok.get_vocab_size()
    ids_cpu, lens_cpu = encode_batch_to_tensor(tok, train_texts, max_len=max_len)

    counts = torch.bincount(ids_cpu.reshape(-1), minlength=vocab_size).float()
    counts[:5] = 0.0
    log_unigram = torch.log((counts + 1.0) / (counts.sum() + vocab_size)).to(device)

    ids_gpu = ids_cpu.to(device)
    lens_gpu = lens_cpu.to(device)
    lens_np = lens_cpu.numpy()
    n = ids_gpu.shape[0]

    model = CorpusMLM(vocab_size=vocab_size, d_model=192, nhead=4, num_layers=3, dim_ff=512, max_len=max_len).to(device)
    batch_size = 256
    epochs = 26 if n < 12000 else 13
    rng = np.random.default_rng(seed)

    ep_batches = [_make_length_bucketed_batches(lens_np, batch_size, rng, max_len=max_len) for _ in range(epochs)]
    total_steps = sum(len(eb) for eb in ep_batches)
    warmup_steps = max(10, int(0.08 * total_steps))
    peak_lr = 2.0e-3

    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.01, fused=True)
    rtd_pos_w = torch.tensor(8.0, device=device)
    del_pos_w = torch.tensor(10.0, device=device)

    model.train()
    step = 0

    for batches in ep_batches:
        for b_idx_np, max_l in batches:
            idx = torch.from_numpy(b_idx_np).to(device, non_blocking=True)
            x = ids_gpu[idx, :max_l]
            x_lens = lens_gpu[idx]

            valid = (x != PAD_ID) & (x != BOS_ID) & (x != EOS_ID)
            rnd = torch.rand(x.shape, device=device)
            mask_sel = valid & (rnd < 0.15)
            rand_sel = valid & (rnd >= 0.15) & (rnd < 0.20)
            mlm_sel = mask_sel | rand_sel
            rand_toks = torch.randint(5, vocab_size, x.shape, device=device)
            x_in = torch.where(mask_sel, torch.full_like(x, MASK_ID), torch.where(rand_sel, rand_toks, x))
            rtd_valid = valid & (~mask_sel)
            do_del = (step % 3) == 0

            step += 1
            if step <= warmup_steps:
                lr = peak_lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(x_in)
                logits_mlm = model.lm_logits(h[mlm_sel])
                loss_mlm = F.cross_entropy(logits_mlm, x[mlm_sel])
                rtd_logits = model.rtd_head(h[rtd_valid]).squeeze(-1)
                loss_rtd = F.binary_cross_entropy_with_logits(
                    rtd_logits, rand_sel[rtd_valid].float(), pos_weight=rtd_pos_w
                )
                loss = loss_mlm + 0.20 * loss_rtd

                if do_del:
                    x_del, del_tgt, del_val = _build_deleted_batch(x, x_lens)
                    h_del = model.encode(x_del)
                    del_logits = model.del_head(h_del[del_val]).squeeze(-1)
                    loss_del = F.binary_cross_entropy_with_logits(
                        del_logits, del_tgt[del_val], pos_weight=del_pos_w
                    )
                    loss = loss + 0.30 * loss_del

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    last_mlm = float(loss_mlm.item())
    model.eval()
    return model, log_unigram, {"mlm_train_s": time.time() - t0, "mlm_final_loss": last_mlm}


def _run_batched_pos_queries(
    model: CorpusMLM,
    log_unigram: torch.Tensor,
    seq_list: list[list[int]],
    pos_list: list[int],
    target_ids: list[int] | None,
    device: torch.device,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(seq_list)
    if n == 0:
        empty = np.zeros(0, dtype=np.float32)
        return empty, empty, empty, empty, empty

    lens = np.array([len(s) for s in seq_list], dtype=np.int32)
    order = np.argsort(lens)

    out_logp = np.zeros(n, dtype=np.float32)
    out_maxp = np.zeros(n, dtype=np.float32)
    out_top5 = np.zeros(n, dtype=np.float32)
    out_ent = np.zeros(n, dtype=np.float32)
    out_pmi = np.zeros(n, dtype=np.float32)

    with torch.no_grad():
        for start in range(0, n, batch_size):
            b_idx = order[start : start + batch_size]
            B = len(b_idx)
            max_l = int(lens[b_idx[-1]])
            x_np = np.full((B, max_l), PAD_ID, dtype=np.int64)
            q_pos = np.empty(B, dtype=np.int64)
            for bi, orig_i in enumerate(b_idx):
                s = seq_list[orig_i]
                x_np[bi, : len(s)] = s
                q_pos[bi] = pos_list[orig_i]

            x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
            q_t = torch.from_numpy(q_pos).to(device, non_blocking=True)
            ar = torch.arange(B, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(x_t)
                h_q = h[ar, q_t]
                logits = model.lm_logits(h_q).float()

            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            ent = -(probs * log_probs).sum(dim=-1)
            top5_vals, top5_idx = torch.topk(probs, k=min(5, probs.shape[-1]), dim=-1)
            maxp = top5_vals[:, 0]
            top5 = top5_vals.sum(dim=-1)
            top1_idx = top5_idx[:, 0]
            top1_pmi = log_probs[ar, top1_idx] - log_unigram[top1_idx]

            out_maxp[b_idx] = maxp.cpu().numpy()
            out_top5[b_idx] = top5.cpu().numpy()
            out_ent[b_idx] = ent.cpu().numpy()
            out_pmi[b_idx] = top1_pmi.cpu().numpy()

            if target_ids is not None:
                tgt_np = np.array([target_ids[i] for i in b_idx], dtype=np.int64)
                tgt_t = torch.from_numpy(tgt_np).to(device, non_blocking=True)
                out_logp[b_idx] = log_probs[ar, tgt_t].cpu().numpy()

    return out_logp, out_maxp, out_top5, out_ent, out_pmi


@torch.no_grad()
def extract_mlm_features(
    model: CorpusMLM,
    log_unigram: torch.Tensor,
    tok: Tokenizer,
    texts: list[str],
    device: torch.device,
    max_len: int = 128,
    max_gaps: int = 24,
) -> list[dict[str, float]]:
    model.eval()
    n = len(texts)
    encs = tok.encode_batch(texts)
    max_content = max_len - 2

    ids_cpu, lens_cpu = encode_batch_to_tensor(tok, texts, max_len=max_len)
    rtd_scores_per_verse: list[np.ndarray] = [np.zeros(0, dtype=np.float32)] * n
    del_scores_per_verse: list[np.ndarray] = [np.zeros(0, dtype=np.float32)] * n
    order = np.argsort(lens_cpu.numpy())
    bs = 512
    for start in range(0, n, bs):
        b_idx = order[start : start + bs]
        max_l = int(lens_cpu[b_idx[-1]].item())
        x_t = ids_cpu[b_idx, :max_l].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(x_t)
            rtd_p = torch.sigmoid(model.rtd_head(h).squeeze(-1)).float().cpu().numpy()
            del_p = torch.sigmoid(model.del_head(h).squeeze(-1)).float().cpu().numpy()
        for bi, orig_i in enumerate(b_idx):
            L_cont = int(lens_cpu[orig_i].item()) - 2
            if L_cont > 0:
                rtd_scores_per_verse[orig_i] = rtd_p[bi, 1 : 1 + L_cont]
                del_scores_per_verse[orig_i] = del_p[bi, 1 : 1 + L_cont]

    pll_seqs: list[list[int]] = []
    pll_pos: list[int] = []
    pll_tgts: list[int] = []
    pll_ranges: list[tuple[int, int]] = []
    word_token_groups: list[list[list[int]]] = []
    n_words_list: list[int] = []
    n_tokens_list: list[int] = []

    gap_seqs: list[list[int]] = []
    gap_pos: list[int] = []
    gap_ranges: list[tuple[int, int]] = []

    for i, (txt, enc) in enumerate(zip(texts, encs)):
        ids = enc.ids[:max_content]
        offsets = enc.offsets[:max_content]
        L = len(ids)
        n_tokens_list.append(L)

        word_matches = list(WORD_RE.finditer(txt))
        n_w = len(word_matches)
        n_words_list.append(n_w)

        p_start = len(pll_seqs)
        if L > 0:
            base = [BOS_ID] + ids + [EOS_ID]
            for j in range(L):
                seq = list(base)
                seq[j + 1] = MASK_ID
                pll_seqs.append(seq)
                pll_pos.append(j + 1)
                pll_tgts.append(ids[j])
        pll_ranges.append((p_start, len(pll_seqs)))

        groups: list[list[int]] = []
        gap_tok_indices: list[int] = []
        if L > 0 and n_w >= 2:
            t_ptr = 0
            for wi, wm in enumerate(word_matches):
                ws, we = wm.start(), wm.end()
                grp = []
                while t_ptr < L and offsets[t_ptr][1] <= ws:
                    t_ptr += 1
                tok_first = t_ptr
                while t_ptr < L and offsets[t_ptr][0] < we:
                    if offsets[t_ptr][1] > ws:
                        grp.append(t_ptr)
                    t_ptr += 1
                if grp:
                    groups.append(grp)
                    if wi > 0:
                        gap_tok_indices.append(grp[0])
                elif wi > 0 and tok_first < L:
                    gap_tok_indices.append(tok_first)
        elif L >= 4:
            gap_tok_indices = list(range(1, L))
        word_token_groups.append(groups)

        gap_tok_indices = sorted({g for g in gap_tok_indices if 0 < g < L})
        if len(gap_tok_indices) > max_gaps:
            pick = np.linspace(0, len(gap_tok_indices) - 1, max_gaps, dtype=int)
            gap_tok_indices = [gap_tok_indices[k] for k in pick]

        g_start = len(gap_seqs)
        if L >= 2 and gap_tok_indices:
            ids_fit = ids[: max_content - 1]
            L_fit = len(ids_fit)
            for g in gap_tok_indices:
                if g <= L_fit:
                    seq = [BOS_ID] + ids_fit[:g] + [MASK_ID] + ids_fit[g:] + [EOS_ID]
                    gap_seqs.append(seq)
                    gap_pos.append(g + 1)
        gap_ranges.append((g_start, len(gap_seqs)))

    pll_logp, _pll_maxp, _pll_top5, pll_ent, _pll_pmi = _run_batched_pos_queries(
        model, log_unigram, pll_seqs, pll_pos, pll_tgts, device, batch_size=1024
    )
    _gap_logp, gap_maxp, gap_top5, gap_ent, gap_pmi = _run_batched_pos_queries(
        model, log_unigram, gap_seqs, gap_pos, None, device, batch_size=1024
    )

    out_feats: list[dict[str, float]] = []
    for i in range(n):
        txt = texts[i]
        L = n_tokens_list[i]
        n_w = n_words_list[i]
        n_c = len(txt.strip())

        ps, pe = pll_ranges[i]
        if pe > ps:
            lp = pll_logp[ps:pe]
            en = pll_ent[ps:pe]
            lp_sorted = np.sort(lp)
            pll_mean = float(np.mean(lp))
            pll_med = float(np.median(lp))
            pll_min = float(lp_sorted[0])
            pll_2nd = float(lp_sorted[1]) if len(lp_sorted) >= 2 else pll_min
            pll_p10 = float(np.percentile(lp, 10))
            pll_std = float(np.std(lp))
            pll_spike = pll_med - pll_min
            pll_spike2 = pll_med - pll_2nd
            pll_top3 = float(np.mean(lp_sorted[: min(3, len(lp_sorted))]))
            ent_mean = float(np.mean(en))
            ent_max = float(np.max(en))

            groups = word_token_groups[i]
            if groups:
                w_plls = np.array([float(np.mean(lp[g])) for g in groups], dtype=np.float32)
                w_sorted = np.sort(w_plls)
                w_min = float(w_sorted[0])
                w_2nd = float(w_sorted[1]) if len(w_sorted) >= 2 else w_min
                w_spike = float(np.median(w_plls)) - w_min
            else:
                w_min, w_2nd, w_spike = pll_min, pll_2nd, pll_spike
        else:
            pll_mean = pll_med = -12.0
            pll_min = pll_2nd = pll_p10 = pll_top3 = w_min = w_2nd = -15.0
            pll_std = pll_spike = pll_spike2 = w_spike = 0.0
            ent_mean = ent_max = 8.0

        rtd = rtd_scores_per_verse[i]
        if len(rtd) > 0:
            rtd_s = np.sort(rtd)
            rtd_max = float(rtd_s[-1])
            rtd_top2 = float(rtd_s[-2]) if len(rtd_s) >= 2 else rtd_max
            rtd_mean = float(np.mean(rtd))
            rtd_p90 = float(np.percentile(rtd, 90))
        else:
            rtd_max = rtd_top2 = rtd_mean = rtd_p90 = 1.0

        dl = del_scores_per_verse[i]
        if len(dl) > 0:
            dl_s = np.sort(dl)
            del_max = float(dl_s[-1])
            del_top2 = float(dl_s[-2]) if len(dl_s) >= 2 else del_max
            del_mean = float(np.mean(dl))
            del_spike = del_max - float(np.median(dl))
        else:
            del_max = del_top2 = del_mean = del_spike = 0.0

        gs, ge = gap_ranges[i]
        if ge > gs:
            gm = gap_maxp[gs:ge]
            gt5 = gap_top5[gs:ge]
            ge_v = gap_ent[gs:ge]
            gp_v = gap_pmi[gs:ge]
            gm_s = np.sort(gm)
            ge_s = np.sort(ge_v)
            gp_s = np.sort(gp_v)
            gap_conf_max = float(gm_s[-1])
            gap_conf_top2 = float(gm_s[-2]) if len(gm_s) >= 2 else gap_conf_max
            gap_conf_mean = float(np.mean(gm))
            gap_conf_spike = gap_conf_max - float(np.median(gm))
            gap_top5_max = float(np.max(gt5))
            gap_ent_min = float(ge_s[0])
            gap_ent_2nd = float(ge_s[1]) if len(ge_s) >= 2 else gap_ent_min
            gap_ent_mean = float(np.mean(ge_v))
            gap_ent_spike = float(np.median(ge_v)) - gap_ent_min
            gap_pmi_max = float(gp_s[-1])
            gap_pmi_spike = gap_pmi_max - float(np.median(gp_v))
        else:
            gap_conf_max = gap_conf_top2 = gap_conf_mean = gap_conf_spike = gap_top5_max = 0.0
            gap_ent_min = gap_ent_2nd = gap_ent_mean = 8.0
            gap_ent_spike = gap_pmi_max = gap_pmi_spike = 0.0

        out_feats.append(
            {
                "nlm_pll_mean": pll_mean,
                "nlm_pll_median": pll_med,
                "nlm_pll_min": pll_min,
                "nlm_pll_2nd_min": pll_2nd,
                "nlm_pll_p10": pll_p10,
                "nlm_pll_std": pll_std,
                "nlm_pll_spike": pll_spike,
                "nlm_pll_spike2": pll_spike2,
                "nlm_pll_top3_mean": pll_top3,
                "nlm_pll_entropy_mean": ent_mean,
                "nlm_pll_entropy_max": ent_max,
                "nlm_word_pll_min": w_min,
                "nlm_word_pll_2nd_min": w_2nd,
                "nlm_word_pll_spike": w_spike,
                "nlm_oov_subword_ratio": float(L) / max(float(n_w), 1.0),
                "nlm_subword_per_char": float(L) / max(float(n_c), 1.0),
                "nlm_rtd_max": rtd_max,
                "nlm_rtd_top2": rtd_top2,
                "nlm_rtd_mean": rtd_mean,
                "nlm_rtd_p90": rtd_p90,
                "nlm_del_max": del_max,
                "nlm_del_top2": del_top2,
                "nlm_del_mean": del_mean,
                "nlm_del_spike": del_spike,
                "nlm_gap_infill_conf_max": gap_conf_max,
                "nlm_gap_infill_conf_top2": gap_conf_top2,
                "nlm_gap_infill_conf_mean": gap_conf_mean,
                "nlm_gap_infill_conf_spike": gap_conf_spike,
                "nlm_gap_infill_top5_max": gap_top5_max,
                "nlm_gap_infill_entropy_min": gap_ent_min,
                "nlm_gap_infill_entropy_2nd_min": gap_ent_2nd,
                "nlm_gap_infill_entropy_mean": gap_ent_mean,
                "nlm_gap_infill_entropy_spike": gap_ent_spike,
                "nlm_gap_infill_pmi_max": gap_pmi_max,
                "nlm_gap_infill_pmi_spike": gap_pmi_spike,
            }
        )

    return out_feats


# =============================================================================
# Model B: CorpusCLIP (2-layer Fast Dual-Encoder + InfoNCE + Hard Negatives)
# =============================================================================


class TextEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.emb_ln = nn.LayerNorm(d_model)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([FastTransformerBlock(d_model, nhead, dim_ff, dropout) for _ in range(num_layers)])
        self.final_ln = nn.LayerNorm(d_model)
        self.attn_score = nn.Linear(d_model, 1)
        self.proj = nn.Linear(d_model * 2, d_model)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[PAD_ID].zero_()
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.emb_drop(self.emb_ln(self.tok_emb(x) + self.pos_emb(pos)))
        pad_mask = x == PAD_ID
        attn_mask = (~pad_mask)[:, None, None, :]
        for blk in self.blocks:
            h = blk(h, attn_mask)
        h = self.final_ln(h)

        valid = (~pad_mask).unsqueeze(-1).to(h.dtype)
        mean_pool = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)

        a_logits = self.attn_score(h).squeeze(-1)
        a_logits = a_logits.masked_fill(pad_mask, -1e4)
        a_weights = F.softmax(a_logits, dim=-1).unsqueeze(-1)
        attn_pool = (h * a_weights).sum(dim=1)

        out = self.proj(torch.cat([mean_pool, attn_pool], dim=-1))
        return F.normalize(out.float(), p=2, dim=-1)


class CorpusCLIP(nn.Module):
    def __init__(
        self,
        src_vocab: int,
        tgt_vocab: int,
        d_model: int = 192,
        nhead: int = 4,
        num_layers: int = 2,
        dim_ff: int = 512,
        max_len: int = 128,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.src_enc = TextEncoder(src_vocab, d_model, nhead, num_layers, dim_ff, max_len, dropout)
        self.tgt_enc = TextEncoder(tgt_vocab, d_model, nhead, num_layers, dim_ff, max_len, dropout)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / 0.07)))

    def forward(self, x_s: torch.Tensor, x_t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        e_s = self.src_enc(x_s)
        e_t = self.tgt_enc(x_t)
        scale = self.logit_scale.clamp(0.0, math.log(35.0)).exp()
        return e_s, e_t, scale


def _make_hard_neg_targets(xt: torch.Tensor, t_lens: torch.Tensor) -> torch.Tensor:
    B, T = xt.shape
    device = xt.device
    half = B // 2
    out = xt.clone()
    ar = torch.arange(T, device=device).unsqueeze(0)

    if half > 0:
        x1 = xt[:half]
        l1 = t_lens[:half]
        drop_len = ((l1 - 2).float() * (0.20 + 0.18 * torch.rand(half, device=device))).long().clamp(min=2)
        max_st = (l1 - 2 - drop_len).clamp(min=1)
        st = 1 + (torch.rand(half, device=device) * max_st.float()).long()
        shift = (ar >= st.unsqueeze(1)).long() * drop_len.unsqueeze(1)
        src_idx = ar + shift
        in_b = src_idx < T
        out[:half] = torch.where(in_b, torch.gather(x1, 1, src_idx.clamp(max=T - 1)), torch.full_like(x1, PAD_ID))

    if B - half > 1:
        x2 = xt[half:]
        l2 = t_lens[half:]
        partner = torch.roll(x2, shifts=1, dims=0)
        valid2 = (
            (x2 != PAD_ID)
            & (x2 != BOS_ID)
            & (x2 != EOS_ID)
            & (partner != PAD_ID)
            & (partner != BOS_ID)
            & (partner != EOS_ID)
        )
        span_w = torch.randint(2, 6, (B - half,), device=device)
        max_s = (l2 - 2 - span_w).clamp(min=1)
        st2 = 1 + (torch.rand(B - half, device=device) * max_s.float()).long()
        splice_mask = valid2 & (ar >= st2.unsqueeze(1)) & (ar < (st2 + span_w).unsqueeze(1))
        out[half:] = torch.where(splice_mask, partner, x2)

    return out


def train_corpus_clip(
    train_src: list[str],
    train_tgt: list[str],
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    device: torch.device,
    max_len: int = 128,
    seed: int = 20261127,
) -> tuple[CorpusCLIP, dict[str, float]]:
    set_seed(seed + 101)
    t0 = time.time()
    s_ids, s_lens = encode_batch_to_tensor(src_tok, train_src, max_len=max_len)
    t_ids, t_lens = encode_batch_to_tensor(tgt_tok, train_tgt, max_len=max_len)
    s_ids, s_lens = s_ids.to(device), s_lens.to(device)
    t_ids, t_lens = t_ids.to(device), t_lens.to(device)
    s_lens_np = s_lens.cpu().numpy()
    t_lens_np = t_lens.cpu().numpy()
    n = s_ids.shape[0]

    model = CorpusCLIP(
        src_vocab=src_tok.get_vocab_size(),
        tgt_vocab=tgt_tok.get_vocab_size(),
        d_model=192,
        nhead=4,
        num_layers=2,
        dim_ff=512,
        max_len=max_len,
        dropout=0.15,
    ).to(device)

    batch_size = 256
    epochs = 28 if n < 12000 else 12
    rng = np.random.default_rng(seed + 101)

    ep_batches = []
    for _ in range(epochs):
        perm = rng.permutation(n)
        batches = []
        for st in range(0, n, batch_size):
            b = perm[st : st + batch_size]
            if len(b) < 8:
                continue
            ms = min(max_len, ((int(s_lens_np[b].max()) + 7) // 8) * 8)
            mt = min(max_len, ((int(t_lens_np[b].max()) + 7) // 8) * 8)
            batches.append((b, ms, mt))
        ep_batches.append(batches)

    total_steps = sum(len(eb) for eb in ep_batches)
    warmup_steps = max(10, int(0.08 * total_steps))
    peak_lr = 2.5e-3

    opt = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=0.03, fused=True)
    model.train()
    step = 0
    hard_start_step = int(0.40 * total_steps)

    for batches in ep_batches:
        for b_idx_np, ms, mt in batches:
            idx = torch.from_numpy(b_idx_np).to(device, non_blocking=True)
            B = idx.shape[0]
            xs = s_ids[idx, :ms]
            xt = t_ids[idx, :mt]
            tl = t_lens[idx]

            step += 1
            if step <= warmup_steps:
                lr = peak_lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = peak_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                e_s, e_t, scale = model(xs, xt)
                logits = (e_s @ e_t.T) * scale
                labels = torch.arange(B, device=device)
                loss_sym = 0.5 * (
                    F.cross_entropy(logits, labels, label_smoothing=0.03)
                    + F.cross_entropy(logits.T, labels, label_smoothing=0.03)
                )
                if step >= hard_start_step and (step % 2 == 0):
                    xt_hard = _make_hard_neg_targets(xt, tl)
                    e_t_hard = model.tgt_enc(xt_hard)
                    sim_pos = (e_s * e_t).sum(dim=-1)
                    sim_hard = (e_s * e_t_hard).sum(dim=-1)
                    loss_margin = F.relu(sim_hard - sim_pos + 0.12).mean()
                    logits_ext = torch.cat([logits, (e_s @ e_t_hard.T) * scale], dim=-1)
                    loss_ext = F.cross_entropy(logits_ext, labels, label_smoothing=0.03)
                    loss = 0.55 * loss_sym + 0.45 * loss_ext + 0.50 * loss_margin
                else:
                    loss = loss_sym

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    last_loss = float(loss.item())
    model.eval()
    return model, {"clip_train_s": time.time() - t0, "clip_final_loss": last_loss}


@torch.no_grad()
def encode_texts_clip(
    enc_module: TextEncoder,
    tok: Tokenizer,
    texts: list[str],
    device: torch.device,
    max_len: int = 128,
    batch_size: int = 1024,
) -> torch.Tensor:
    n = len(texts)
    if n == 0:
        return torch.zeros((0, 192), dtype=torch.float32, device=device)
    ids_cpu, lens_cpu = encode_batch_to_tensor(tok, texts, max_len=max_len)
    order = np.argsort(lens_cpu.numpy())
    out = torch.empty((n, 192), dtype=torch.float32, device=device)
    enc_module.eval()
    for start in range(0, n, batch_size):
        b_idx = order[start : start + batch_size]
        max_l = int(lens_cpu[b_idx[-1]].item())
        x_t = ids_cpu[b_idx, :max_l].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            emb = enc_module(x_t)
        out[torch.from_numpy(b_idx).to(device)] = emb.float()
    return out


def _batch_pearson(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_c = a - a.mean(dim=-1, keepdim=True)
    b_c = b - b.mean(dim=-1, keepdim=True)
    num = (a_c * b_c).sum(dim=-1)
    den = torch.sqrt((a_c * a_c).sum(dim=-1) * (b_c * b_c).sum(dim=-1)).clamp(min=1e-8)
    return num / den


def _loto_variants(text: str, tok: Tokenizer, max_variants: int = 36) -> list[str]:
    words = text.split()
    if len(words) >= 2:
        idxs = list(range(len(words)))
        if len(idxs) > max_variants:
            pick = np.linspace(0, len(idxs) - 1, max_variants, dtype=int)
            idxs = [idxs[k] for k in pick]
        return [" ".join(words[:j] + words[j + 1 :]) for j in idxs]
    ids = tok.encode(text).ids[:120]
    if len(ids) >= 4:
        idxs = list(range(len(ids)))
        if len(idxs) > max_variants:
            pick = np.linspace(0, len(idxs) - 1, max_variants, dtype=int)
            idxs = [idxs[k] for k in pick]
        return [tok.decode(ids[:j] + ids[j + 1 :]) for j in idxs]
    return []


@torch.no_grad()
def extract_clip_features(
    model: CorpusCLIP,
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    S_corpus: torch.Tensor,
    T_corpus: torch.Tensor,
    sources: list[str],
    candidates: list[str],
    device: torch.device,
    max_len: int = 128,
) -> list[dict[str, float]]:
    model.eval()
    n = len(sources)
    n_corp = S_corpus.shape[0]
    anchors = torch.from_numpy(np.linspace(0, n_corp - 1, 16, dtype=np.int64)).to(device)

    E_s = encode_texts_clip(model.src_enc, src_tok, sources, device, max_len=max_len)
    E_t = encode_texts_clip(model.tgt_enc, tgt_tok, candidates, device, max_len=max_len)

    empty_cand = np.array([len((c or "").strip()) == 0 for c in candidates], dtype=bool)
    clip_cos = (E_s * E_t).sum(dim=-1)

    s2t_top1 = np.zeros(n, dtype=np.float32)
    s2t_top5 = np.zeros(n, dtype=np.float32)
    t2s_top1 = np.zeros(n, dtype=np.float32)
    t2s_top5 = np.zeros(n, dtype=np.float32)
    log_rank_s2t = np.zeros(n, dtype=np.float32)
    log_rank_t2s = np.zeros(n, dtype=np.float32)

    rsa_fwd_p = np.zeros(n, dtype=np.float32)
    rsa_fwd_mae = np.zeros(n, dtype=np.float32)
    rsa_fwd_tgt_mean = np.zeros(n, dtype=np.float32)
    rsa_rev_p = np.zeros(n, dtype=np.float32)
    rsa_rev_mae = np.zeros(n, dtype=np.float32)
    rsa_rev_src_mean = np.zeros(n, dtype=np.float32)
    rsa_jacc = np.zeros(n, dtype=np.float32)

    k_rsa = min(16, n_corp)
    chunk = 512
    for st in range(0, n, chunk):
        ed = min(n, st + chunk)
        es = E_s[st:ed]
        et = E_t[st:ed]
        cc = clip_cos[st:ed].unsqueeze(-1)
        B = ed - st

        sim_s2t = es @ T_corpus.T
        vals_s2t, _ = torch.topk(sim_s2t, k=5, dim=-1)
        s2t_top1[st:ed] = vals_s2t[:, 0].cpu().numpy()
        s2t_top5[st:ed] = vals_s2t.mean(dim=-1).cpu().numpy()
        cnt_s2t = (sim_s2t > cc).sum(dim=-1).float()
        log_rank_s2t[st:ed] = (-torch.log1p(cnt_s2t)).cpu().numpy()
        del sim_s2t

        sim_t2s = et @ S_corpus.T
        vals_t2s, _ = torch.topk(sim_t2s, k=5, dim=-1)
        t2s_top1[st:ed] = vals_t2s[:, 0].cpu().numpy()
        t2s_top5[st:ed] = vals_t2s.mean(dim=-1).cpu().numpy()
        cnt_t2s = (sim_t2s > cc).sum(dim=-1).float()
        log_rank_t2s[st:ed] = (-torch.log1p(cnt_t2s)).cpu().numpy()
        del sim_t2s

        sim_ss = es @ S_corpus.T
        _, idx_fwd_nbr = torch.topk(sim_ss, k=k_rsa, dim=-1)
        sim_tt = et @ T_corpus.T
        _, idx_rev_nbr = torch.topk(sim_tt, k=k_rsa, dim=-1)

        anc_exp = anchors.unsqueeze(0).expand(B, -1)
        I_fwd = torch.cat([idx_fwd_nbr, anc_exp], dim=-1)
        I_rev = torch.cat([idx_rev_nbr, anc_exp], dim=-1)

        vs_fwd = torch.gather(sim_ss, 1, I_fwd)
        vt_fwd = torch.gather(sim_tt, 1, I_fwd)
        rsa_fwd_p[st:ed] = _batch_pearson(vs_fwd, vt_fwd).cpu().numpy()
        rsa_fwd_mae[st:ed] = (vs_fwd - vt_fwd).abs().mean(dim=-1).cpu().numpy()
        rsa_fwd_tgt_mean[st:ed] = vt_fwd[:, :k_rsa].mean(dim=-1).cpu().numpy()

        vs_rev = torch.gather(sim_ss, 1, I_rev)
        vt_rev = torch.gather(sim_tt, 1, I_rev)
        rsa_rev_p[st:ed] = _batch_pearson(vs_rev, vt_rev).cpu().numpy()
        rsa_rev_mae[st:ed] = (vs_rev - vt_rev).abs().mean(dim=-1).cpu().numpy()
        rsa_rev_src_mean[st:ed] = vs_rev[:, :k_rsa].mean(dim=-1).cpu().numpy()

        f_np = idx_fwd_nbr.cpu().numpy()
        r_np = idx_rev_nbr.cpu().numpy()
        for bi in range(B):
            sf = set(f_np[bi].tolist())
            sr = set(r_np[bi].tolist())
            rsa_jacc[st + bi] = float(len(sf & sr)) / float(len(sf | sr))
        del sim_ss, sim_tt

    cos_np = clip_cos.cpu().numpy()

    tgt_loto_texts: list[str] = []
    tgt_loto_ranges: list[tuple[int, int]] = []
    for cand in candidates:
        s0 = len(tgt_loto_texts)
        if (cand or "").strip():
            tgt_loto_texts.extend(_loto_variants(cand, tgt_tok, max_variants=36))
        tgt_loto_ranges.append((s0, len(tgt_loto_texts)))

    E_t_loto = encode_texts_clip(model.tgt_enc, tgt_tok, tgt_loto_texts, device, max_len=max_len, batch_size=1024)
    if len(tgt_loto_texts) > 0:
        owner_idx = np.empty(len(tgt_loto_texts), dtype=np.int64)
        for i, (a, b) in enumerate(tgt_loto_ranges):
            if b > a:
                owner_idx[a:b] = i
        owner_t = torch.from_numpy(owner_idx).to(device)
        tgt_loto_cos = (E_s[owner_t] * E_t_loto).sum(dim=-1).cpu().numpy()
    else:
        tgt_loto_cos = np.zeros(0, dtype=np.float32)

    uniq_src_map: dict[str, int] = {}
    uniq_srcs: list[str] = []
    src_to_uid: list[int] = []
    for s in sources:
        uid = uniq_src_map.get(s)
        if uid is None:
            uid = len(uniq_srcs)
            uniq_src_map[s] = uid
            uniq_srcs.append(s)
        src_to_uid.append(uid)

    src_loto_texts: list[str] = []
    src_loto_ranges: list[tuple[int, int]] = []
    for s in uniq_srcs:
        s0 = len(src_loto_texts)
        if (s or "").strip():
            src_loto_texts.extend(_loto_variants(s, src_tok, max_variants=36))
        src_loto_ranges.append((s0, len(src_loto_texts)))

    E_s_loto = encode_texts_clip(model.src_enc, src_tok, src_loto_texts, device, max_len=max_len, batch_size=1024)
    src_loto_by_uid: list[torch.Tensor | None] = [
        E_s_loto[a:b] if b > a else None for a, b in src_loto_ranges
    ]

    out_feats: list[dict[str, float]] = []
    for i in range(n):
        if empty_cand[i]:
            out_feats.append(
                {
                    "clip_cos": -1.0,
                    "clip_s2t_top1": float(s2t_top1[i]),
                    "clip_s2t_top5_mean": float(s2t_top5[i]),
                    "clip_t2s_top1": 0.0,
                    "clip_t2s_top5_mean": 0.0,
                    "clip_margin": -1.5,
                    "clip_margin_top5": -1.5,
                    "clip_rev_margin": -1.5,
                    "clip_rev_margin_top5": -1.5,
                    "clip_csls": -2.0,
                    "clip_log_rank_s2t": -math.log1p(n_corp),
                    "clip_log_rank_t2s": -math.log1p(n_corp),
                    "clip_rsa_fwd_pearson": 0.0,
                    "clip_rsa_fwd_mae": 1.0,
                    "clip_rsa_fwd_top16_tgt_mean": 0.0,
                    "clip_rsa_rev_pearson": 0.0,
                    "clip_rsa_rev_mae": 1.0,
                    "clip_rsa_rev_top16_src_mean": 0.0,
                    "clip_rsa_sym_pearson": 0.0,
                    "clip_rsa_nbr_jaccard": 0.0,
                    "clip_loto_improve_max": 0.0,
                    "clip_loto_improve_top2": 0.0,
                    "clip_loto_improve_pos_frac": 0.0,
                    "clip_loto_improve_pos_sum": 0.0,
                    "clip_loto_improve_spike": 0.0,
                    "clip_loto_drop_max": 0.0,
                    "clip_loto_delta_mean": 0.0,
                    "clip_loto_delta_std": 0.0,
                    "clip_src_loto_improve_max": 0.0,
                    "clip_src_loto_improve_top2": 0.0,
                    "clip_src_loto_improve_pos_frac": 0.0,
                    "clip_src_loto_improve_pos_sum": 0.0,
                    "clip_src_loto_improve_spike": 0.0,
                    "clip_src_loto_drop_max": 0.0,
                    "clip_src_loto_delta_mean": 0.0,
                }
            )
            continue

        c = float(cos_np[i])
        ta, tb = tgt_loto_ranges[i]
        if tb > ta:
            deltas = tgt_loto_cos[ta:tb] - c
            ds = np.sort(deltas)
            imp_max = float(ds[-1])
            imp_top2 = float(ds[-2]) if len(ds) >= 2 else imp_max
            imp_pos_frac = float(np.mean(deltas > 0.0))
            imp_pos_sum = float(np.sum(np.maximum(deltas, 0.0)))
            imp_spike = imp_max - float(np.median(deltas))
            drop_max = float(-ds[0])
            d_mean = float(np.mean(deltas))
            d_std = float(np.std(deltas))
        else:
            imp_max = imp_top2 = imp_pos_frac = imp_pos_sum = imp_spike = drop_max = d_mean = d_std = 0.0

        sl_embs = src_loto_by_uid[src_to_uid[i]]
        if sl_embs is not None:
            s_deltas = ((sl_embs @ E_t[i]) - c).cpu().numpy()
            ss = np.sort(s_deltas)
            s_imp_max = float(ss[-1])
            s_imp_top2 = float(ss[-2]) if len(ss) >= 2 else s_imp_max
            s_imp_pos_frac = float(np.mean(s_deltas > 0.0))
            s_imp_pos_sum = float(np.sum(np.maximum(s_deltas, 0.0)))
            s_imp_spike = s_imp_max - float(np.median(s_deltas))
            s_drop_max = float(-ss[0])
            s_d_mean = float(np.mean(s_deltas))
        else:
            s_imp_max = s_imp_top2 = s_imp_pos_frac = s_imp_pos_sum = s_imp_spike = s_drop_max = s_d_mean = 0.0

        rf = float(rsa_fwd_p[i])
        rr = float(rsa_rev_p[i])
        out_feats.append(
            {
                "clip_cos": c,
                "clip_s2t_top1": float(s2t_top1[i]),
                "clip_s2t_top5_mean": float(s2t_top5[i]),
                "clip_t2s_top1": float(t2s_top1[i]),
                "clip_t2s_top5_mean": float(t2s_top5[i]),
                "clip_margin": c - float(s2t_top1[i]),
                "clip_margin_top5": c - float(s2t_top5[i]),
                "clip_rev_margin": c - float(t2s_top1[i]),
                "clip_rev_margin_top5": c - float(t2s_top5[i]),
                "clip_csls": 2.0 * c - float(s2t_top5[i]) - float(t2s_top5[i]),
                "clip_log_rank_s2t": float(log_rank_s2t[i]),
                "clip_log_rank_t2s": float(log_rank_t2s[i]),
                "clip_rsa_fwd_pearson": rf,
                "clip_rsa_fwd_mae": float(rsa_fwd_mae[i]),
                "clip_rsa_fwd_top16_tgt_mean": float(rsa_fwd_tgt_mean[i]),
                "clip_rsa_rev_pearson": rr,
                "clip_rsa_rev_mae": float(rsa_rev_mae[i]),
                "clip_rsa_rev_top16_src_mean": float(rsa_rev_src_mean[i]),
                "clip_rsa_sym_pearson": 0.5 * (rf + rr),
                "clip_rsa_nbr_jaccard": float(rsa_jacc[i]),
                "clip_loto_improve_max": imp_max,
                "clip_loto_improve_top2": imp_top2,
                "clip_loto_improve_pos_frac": imp_pos_frac,
                "clip_loto_improve_pos_sum": imp_pos_sum,
                "clip_loto_improve_spike": imp_spike,
                "clip_loto_drop_max": drop_max,
                "clip_loto_delta_mean": d_mean,
                "clip_loto_delta_std": d_std,
                "clip_src_loto_improve_max": s_imp_max,
                "clip_src_loto_improve_top2": s_imp_top2,
                "clip_src_loto_improve_pos_frac": s_imp_pos_frac,
                "clip_src_loto_improve_pos_sum": s_imp_pos_sum,
                "clip_src_loto_improve_spike": s_imp_spike,
                "clip_src_loto_drop_max": s_drop_max,
                "clip_src_loto_delta_mean": s_d_mean,
            }
        )

    return out_feats


# =============================================================================
# Unified Per-Language Pipeline with Strictly Out-of-Fold Calibration
# =============================================================================


class NeuralCorpusPack:
    """Trains BPE + CorpusMLM + CorpusCLIP from scratch on train_sub and calibrates on held-out cal_set."""

    def __init__(
        self,
        corpus_rows: list[dict[str, str]],
        device: torch.device,
        cal_size: int = 200,
        max_len: int = 128,
        seed: int = 20261127,
    ) -> None:
        t0 = time.time()
        self.device = device
        self.max_len = max_len

        n = len(corpus_rows)
        cal_idx = set(np.linspace(0, n - 1, min(cal_size, max(50, n // 10)), dtype=int).tolist())
        train_rows = [corpus_rows[i] for i in range(n) if i not in cal_idx]
        cal_rows = [corpus_rows[i] for i in sorted(cal_idx)]

        train_src = [r["source"] for r in train_rows]
        train_tgt = [r["gold"] for r in train_rows]
        cal_src = [r["source"] for r in cal_rows]
        cal_tgt = [r["gold"] for r in cal_rows]

        vocab_size = 2048 if len(train_rows) < 12000 else 3072
        t_tok = time.time()
        self.src_tok = train_bpe_tokenizer(train_src, vocab_size=vocab_size)
        self.tgt_tok = train_bpe_tokenizer(train_tgt, vocab_size=vocab_size)
        tok_s = time.time() - t_tok

        self.mlm, self.log_unigram, mlm_stats = train_corpus_mlm(
            train_tgt, self.tgt_tok, device, max_len=max_len, seed=seed
        )
        self.clip, clip_stats = train_corpus_clip(
            train_src, train_tgt, self.src_tok, self.tgt_tok, device, max_len=max_len, seed=seed
        )

        t_ref = time.time()
        self.S_corpus = encode_texts_clip(self.clip.src_enc, self.src_tok, train_src, device, max_len=max_len)
        self.T_corpus = encode_texts_clip(self.clip.tgt_enc, self.tgt_tok, train_tgt, device, max_len=max_len)
        ref_s = time.time() - t_ref

        t_cal = time.time()
        cal_raw = self._extract_raw(cal_src, cal_tgt)
        self.raw_keys = sorted(cal_raw[0].keys())
        cal_mat = np.array([[d[k] for k in self.raw_keys] for d in cal_raw], dtype=np.float64)
        cal_mat = np.nan_to_num(cal_mat, nan=0.0, posinf=0.0, neginf=0.0)
        self.cal_mu = np.mean(cal_mat, axis=0)
        self.cal_sd = np.maximum(np.std(cal_mat, axis=0), 1e-6)
        self.all_keys = self.raw_keys + [f"z_{k}" for k in self.raw_keys]

        cal_es = encode_texts_clip(self.clip.src_enc, self.src_tok, cal_src, device, max_len=max_len)
        cal_et = encode_texts_clip(self.clip.tgt_enc, self.tgt_tok, cal_tgt, device, max_len=max_len)
        sim_cal = cal_es @ cal_et.T
        r1 = float((sim_cal.argmax(dim=-1) == torch.arange(len(cal_src), device=device)).float().mean().item())

        self.stats = {
            "n_train": len(train_rows),
            "n_cal": len(cal_rows),
            "vocab": vocab_size,
            "tok_s": tok_s,
            "ref_s": ref_s,
            "cal_s": time.time() - t_cal,
            "cal_clip_r1_200": r1,
            "fit_total_s": time.time() - t0,
            **mlm_stats,
            **clip_stats,
        }

    def _extract_raw(self, sources: list[str], candidates: list[str]) -> list[dict[str, float]]:
        mlm_f = extract_mlm_features(
            self.mlm, self.log_unigram, self.tgt_tok, candidates, self.device, max_len=self.max_len
        )
        clip_f = extract_clip_features(
            self.clip,
            self.src_tok,
            self.tgt_tok,
            self.S_corpus,
            self.T_corpus,
            sources,
            candidates,
            self.device,
            max_len=self.max_len,
        )
        return [{**m, **c} for m, c in zip(mlm_f, clip_f)]

    def extract_matrix(self, sources: list[str], candidates: list[str]) -> np.ndarray:
        raw = self._extract_raw(sources, candidates)
        X_raw = np.array([[d[k] for k in self.raw_keys] for d in raw], dtype=np.float64)
        X_raw = np.nan_to_num(X_raw, nan=0.0, posinf=0.0, neginf=0.0)
        X_z = np.clip((X_raw - self.cal_mu) / self.cal_sd, -10.0, 10.0)
        return np.hstack([X_raw, X_z]).astype(np.float32)
