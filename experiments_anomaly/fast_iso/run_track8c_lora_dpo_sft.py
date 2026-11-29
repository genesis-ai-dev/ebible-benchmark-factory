"""Track 8C (Fast Batched & Apples-to-Apples): Project-Adapted Small Local Models via Pure-PyTorch LoRA.

Tests BOTH Qwen2.5-1.5B-Instruct (1.5B) and Qwen3-4B (4B) across all 5 sparse FLORES-absent languages
(`aii`, `sus`, `gun`, `agr`, `kue`) on the EXACT frozen 100-verse panel (`panel_100.json`), strictly zero-leakage
(excluding all 20 eval verses +- 5 verse buffer from every training set, retriever, and scorer):

  Matched Apples-to-Apples Comparisons (IDENTICAL prompt retriever & glossary for Base vs Adapted!):
    - M=50  : Base(M=50)  vs  R1: Pure Self-Play Consistency-DPO (M=50 validated + 80 UNTRANSLATED verses, 0 extra gold!)
    - M=200 : Base(M=200) vs  R2: Project SFT LoRA (M=200)  vs  R3: SFT(M=200) + Self-Play Consistency-DPO (+80 untranslated)
    - M=1000: Base(M=1000) vs R4: Project SFT LoRA (M=1000) vs  R4+Full10Shot (exact panel_100.json prompt vs 27B/Gemma-4!)

Direct comparison against frozen ceilings on panel_100.json:
  Qwen2.5-1.5B Base Greedy = 32.24 | Qwen3-4B Base Greedy = 35.09 | Qwen3.8-27B Greedy = 40.04 | Gemma-4-26B-A4B Greedy = 40.43
"""
from __future__ import annotations

import gc
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_v12 import FastIsomorphismScorerV12
from harness import log_experiment
from span_engine import extract_verse_glossary, format_glossary_hints

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/track8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LADDER_DIR = Path("experiments_anomaly/fast_iso/ladder")

SPARSE5 = [
    ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic", "Syriac"),
    ("sus", "sus-susa.txt", "Susu", "Arabic"),
    ("gun", "gun-gun.txt", "Mbyá Guaraní", "Latin"),
    ("agr", "agr-agr.txt", "Aguaruna", "Latin"),
    ("kue", "kue-kue.txt", "Kuman", "Latin"),
]

TAG_RE = re.compile(r"<translation>\s*(.*?)\s*</translation>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def mbr_scores(cands: list[str]) -> np.ndarray:
    k = len(cands)
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1) if (cands[i] or "").strip() else -1.0
    return out


def soft_fuse(iso: np.ndarray, mbr: np.ndarray, w_iso: float = 0.45) -> int:
    iz = (iso - np.mean(iso)) / (np.std(iso) + 1e-6)
    mz = (mbr - np.mean(mbr)) / (np.std(mbr) + 1e-6)
    return int(np.argmax(w_iso * iz + (1.0 - w_iso) * mz))


def parse_translation(raw: str) -> str:
    txt = THINK_RE.sub("", raw or "").strip()
    m = TAG_RE.search(txt)
    if m:
        return " ".join(m.group(1).split()).strip()
    if "<translation>" in txt.lower():
        idx = txt.lower().find("<translation>")
        txt = txt[idx + len("<translation>"):]
        txt = re.sub(r"</translation>.*$", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
        if txt:
            return " ".join(txt.split()).strip()
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.lower().startswith(("here is", "translation:", "note:", "sure")):
            continue
        return line.strip('"\' ')
    return " ".join(txt.split()).strip()


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scaling = alpha / float(r)
        self.enabled = True
        self.drop = nn.Dropout(dropout)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, r), dtype=torch.float32, device=dev))
        self.reset_lora()

    def reset_lora(self) -> None:
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            self.lora_B.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        h = self.drop(x.float()) if self.training else x.float()
        delta = F.linear(F.linear(h, self.lora_A), self.lora_B) * self.scaling
        return out + delta.to(out.dtype)


def inject_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> list[LoRALinear]:
    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    modules: list[LoRALinear] = []
    for p in model.parameters():
        p.requires_grad_(False)
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if name in targets and isinstance(child, nn.Linear):
                w = LoRALinear(child, r=r, alpha=alpha, dropout=0.05)
                setattr(parent, name, w)
                modules.append(w)
    return modules


def reset_all_lora(lora_mods: list[LoRALinear]) -> None:
    for m in lora_mods:
        m.reset_lora()
        m.enabled = True


def set_lora_enabled(lora_mods: list[LoRALinear], flag: bool) -> None:
    for m in lora_mods:
        m.enabled = flag


def lora_params(lora_mods: list[LoRALinear]) -> list[nn.Parameter]:
    ps = []
    for m in lora_mods:
        ps.append(m.lora_A)
        ps.append(m.lora_B)
    return ps


def build_prompt_msgs(
    src: str,
    lname: str,
    script: str,
    examples: list[dict[str, str]],
    glossary_str: str,
    n_ex: int = 4,
) -> list[dict[str, str]]:
    ex_block = "\n".join(
        f"[{i}] EN: {e['source']} => {lname}: {e['gold']}"
        for i, e in enumerate(examples[:n_ex], 1)
    )
    g_block = f"\nGlossary:\n{glossary_str}" if glossary_str else ""
    sys_msg = (
        f"Translate English into {lname} ({script} script) matching the exact orthography and terminology of the project examples. "
        f"Output ONLY <translation>...</translation>."
    )
    user_msg = f"Examples:\n{ex_block}{g_block}\n\nTranslate:\nEN: {src}"
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def compute_response_logp(
    model: nn.Module,
    prompt_ids: list[int],
    resp_ids: list[int],
    device: torch.device,
    max_len: int = 2048,
) -> tuple[torch.Tensor, int]:
    full = (prompt_ids + resp_ids)[:max_len]
    p_len = min(len(prompt_ids), len(full) - 1)
    r_len = len(full) - p_len
    if r_len <= 0:
        return torch.tensor(0.0, device=device), 0
    inp = torch.tensor([full], dtype=torch.long, device=device)
    logits = model(input_ids=inp).logits[0, p_len - 1 : len(full) - 1, :]
    target = inp[0, p_len:]
    logp = F.log_softmax(logits.float(), dim=-1)
    tok_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return tok_lp.sum(), r_len


def train_sft_lora(
    model: nn.Module,
    tok: Any,
    lora_mods: list[LoRALinear],
    train_pairs: list[tuple[str, str]],
    epochs: int = 2,
    lr: float = 1e-4,
    grad_accum: int = 4,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[float, float, float]:
    t0 = time.time()
    set_lora_enabled(lora_mods, True)
    model.train()
    opt = torch.optim.AdamW(lora_params(lora_mods), lr=lr, weight_decay=0.01)
    rng = random.Random(42)

    tok_data = [
        (tok.encode(p, add_special_tokens=False), tok.encode(r, add_special_tokens=False))
        for p, r in train_pairs
    ]
    total_steps = max(1, (len(tok_data) * epochs) // grad_accum)
    warmup = max(2, total_steps // 10)
    step_i = 0
    losses: list[float] = []

    for _ep in range(epochs):
        rng.shuffle(tok_data)
        opt.zero_grad(set_to_none=True)
        acc = 0
        for p_ids, r_ids in tok_data:
            lp_sum, r_len = compute_response_logp(model, p_ids, r_ids, device, max_len=2048)
            if r_len <= 0:
                continue
            nll = -(lp_sum / r_len)
            losses.append(float(nll.detach().item()))
            (nll / grad_accum).backward()
            acc += 1
            if acc >= grad_accum:
                torch.nn.utils.clip_grad_norm_(lora_params(lora_mods), 1.0)
                step_i += 1
                if step_i <= warmup:
                    cur_lr = lr * (step_i / float(warmup))
                else:
                    prog = min(1.0, (step_i - warmup) / max(1.0, total_steps - warmup))
                    cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * prog))
                for pg in opt.param_groups:
                    pg["lr"] = max(lr * 0.1, cur_lr)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(lora_params(lora_mods), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

    model.eval()
    l_start = float(np.mean(losses[:max(1, len(losses) // 5)])) if losses else 0.0
    l_end = float(np.mean(losses[-max(1, len(losses) // 5):])) if losses else 0.0
    return time.time() - t0, l_start, l_end


def train_dpo_lora(
    model: nn.Module,
    tok: Any,
    lora_mods: list[LoRALinear],
    dpo_triples: list[tuple[str, str, str]],
    epochs: int = 2,
    beta: float = 2.0,
    lr: float = 4e-5,
    grad_accum: int = 4,
    device: torch.device = torch.device("cuda:0"),
) -> tuple[float, float, float]:
    """Length-normalized DPO (beta=2.0) anchored to the exact starting policy."""
    if not dpo_triples:
        return 0.0, 0.0, 0.0
    t0 = time.time()
    rng = random.Random(42)

    tok_items = []
    model.eval()
    set_lora_enabled(lora_mods, True)
    with torch.no_grad():
        for p, rw, rl in dpo_triples:
            p_ids = tok.encode(p, add_special_tokens=False)
            w_ids = tok.encode(rw, add_special_tokens=False)
            l_ids = tok.encode(rl, add_special_tokens=False)
            ref_w, nw = compute_response_logp(model, p_ids, w_ids, device, max_len=2048)
            ref_l, nl = compute_response_logp(model, p_ids, l_ids, device, max_len=2048)
            if nw > 0 and nl > 0:
                tok_items.append((p_ids, w_ids, l_ids, float(ref_w / nw), float(ref_l / nl)))

    set_lora_enabled(lora_mods, True)
    model.train()
    opt = torch.optim.AdamW(lora_params(lora_mods), lr=lr, weight_decay=0.01)
    losses: list[float] = []

    for _ep in range(epochs):
        rng.shuffle(tok_items)
        opt.zero_grad(set_to_none=True)
        acc = 0
        for p_ids, w_ids, l_ids, ref_w, ref_l in tok_items:
            pol_w, nw = compute_response_logp(model, p_ids, w_ids, device, max_len=2048)
            pol_l, nl = compute_response_logp(model, p_ids, l_ids, device, max_len=2048)
            pol_w_avg = pol_w / max(1, nw)
            pol_l_avg = pol_l / max(1, nl)
            margin = beta * ((pol_w_avg - ref_w) - (pol_l_avg - ref_l))
            # Pure KL-anchored DPO (no SFT term on noisy self-play winner!)
            dpo_loss = -F.logsigmoid(margin)
            losses.append(float(dpo_loss.detach().item()))
            (dpo_loss / grad_accum).backward()
            acc += 1
            if acc >= grad_accum:
                torch.nn.utils.clip_grad_norm_(lora_params(lora_mods), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(lora_params(lora_mods), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

    model.eval()
    l_start = float(np.mean(losses[:max(1, len(losses) // 5)])) if losses else 0.0
    l_end = float(np.mean(losses[-max(1, len(losses) // 5):])) if losses else 0.0
    return time.time() - t0, l_start, l_end


def batched_generate(
    model: nn.Module,
    tok: Any,
    prompts: list[str],
    max_new_tokens: int,
    do_sample: bool,
    num_return_sequences: int,
    device: torch.device,
    batch_size: int = 4,
    temperature: float = 0.8,
) -> list[list[str]]:
    """Fast left-padded batched generation returning list[list[str]] (one list of K strings per prompt)."""
    out_all: list[list[str]] = []
    model.eval()
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tok(chunk, return_tensors="pt", padding=True).to(device)
        in_l = enc["input_ids"].shape[1]
        gen_kw: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "num_return_sequences": num_return_sequences,
            "pad_token_id": tok.pad_token_id,
        }
        if do_sample:
            gen_kw["temperature"] = temperature
            gen_kw["top_p"] = 0.95
        with torch.no_grad():
            seq = model.generate(**enc, **gen_kw)
        for bi in range(len(chunk)):
            sub = []
            for ki in range(num_return_sequences):
                row = seq[bi * num_return_sequences + ki, in_l:]
                sub.append(parse_translation(tok.decode(row, skip_special_tokens=True)))
            out_all.append(sub)
    return out_all


def evaluate_on_lang(
    model: nn.Module,
    tok: Any,
    eval_units: list[dict],
    render_fn: Any,
    sc: FastIsomorphismScorerV12,
    eval_examples_fn: Any,
    script: str,
    device: torch.device,
    do_bo8: bool = True,
    n_ex: int = 4,
    bs_eval: int = 4,
) -> dict[str, Any]:
    max_tok = 230 if script != "Latin" else 135
    prompts = []
    for u in eval_units:
        hints = extract_verse_glossary(sc, u["source"], max_terms=8)
        exs = eval_examples_fn(u)
        prompts.append(render_fn(build_prompt_msgs(u["source"], u["lang_name"], u["script"], exs, format_glossary_hints(hints), n_ex=n_ex)))

    # 1. Fast batched Greedy (1x pass!)
    g_lists = batched_generate(model, tok, prompts, max_tok, do_sample=False, num_return_sequences=1, device=device, batch_size=bs_eval)
    greedys = [x[0] for x in g_lists]
    grd_chrfs = [chrf_pp(g, u["gold"]) for g, u in zip(greedys, eval_units)]

    out: dict[str, Any] = {"greedy": float(np.mean(grd_chrfs)), "sample0": greedys[0][:100]}
    if do_bo8:
        # 2. Fast batched Bo8 (bs=2 prompts x 8 = 16 seqs per batch!)
        s_lists = batched_generate(model, tok, prompts, max_tok, do_sample=True, num_return_sequences=8, device=device, batch_size=2, temperature=0.8)
        bo8_chrfs = []
        for u, g_txt, samps in zip(eval_units, greedys, s_lists):
            pool = [g_txt] + samps
            bds = sc.score_batch(u["source"], pool)
            iso = np.array([b.total for b in bds], dtype=np.float64)
            mbr = mbr_scores(pool)
            bo8_chrfs.append(chrf_pp(pool[soft_fuse(iso, mbr, w_iso=0.45)], u["gold"]))
        out["prod_bo8"] = float(np.mean(bo8_chrfs))
    return out


def generate_selfplay_rest_pairs(
    model: nn.Module,
    tok: Any,
    unlabeled_sources: list[str],
    lname: str,
    script: str,
    render_fn: Any,
    sc: FastIsomorphismScorerV12,
    examples_fn: Any,
    device: torch.device,
    k_draws: int = 6,
    bs_gen: int = 4,
    keep_top_frac: float = 0.65,
) -> list[tuple[str, str]]:
    """Consistency-Filtered ReST-EM Self-Play (zero gold labels!):
    Generate K drafts on UNTRANSLATED source verses, pick Best-of-K winner via FastIso v1.2 + MBR,
    filter to the top-consistency winners, and return clean (prompt, winner) pairs for stable SFT distillation!
    """
    max_tok = 220 if script != "Latin" else 130
    eos = tok.eos_token or ""
    prompts = []
    for src in unlabeled_sources:
        hints = extract_verse_glossary(sc, src, max_terms=8)
        exs = examples_fn(src)
        prompts.append(render_fn(build_prompt_msgs(src, lname, script, exs, format_glossary_hints(hints), n_ex=4)))

    all_samps = batched_generate(
        model, tok, prompts, max_tok, do_sample=True, num_return_sequences=k_draws,
        device=device, batch_size=bs_gen, temperature=0.80,
    )
    scored_winners: list[tuple[float, str, str]] = []
    for src, prompt, raw_cands in zip(unlabeled_sources, prompts, all_samps):
        cands = [c for c in dict.fromkeys(raw_cands) if c.strip()]
        if len(cands) < 2:
            continue
        bds = sc.score_batch(src, cands)
        iso = np.array([b.total for b in bds], dtype=np.float64)
        mbr = mbr_scores(cands)
        best_i = soft_fuse(iso, mbr, w_iso=0.45)
        # Rank across verses by source-difficulty residual (so we keep genuinely consistent self-play winners!)
        scored_winners.append((float(bds[best_i].residual), prompt, f"<translation>{cands[best_i]}</translation>{eos}"))

    scored_winners.sort(key=lambda x: x[0], reverse=True)
    n_keep = max(16, int(round(len(scored_winners) * keep_top_frac)))
    return [(p, w) for _, p, w in scored_winners[:n_keep]]


def run_model_lora_suite(model_id: str, tag: str, is_qwen3: bool) -> dict[str, Any]:
    ckpt_path = OUT_DIR / f"track8c_{tag}.json"
    done_langs: dict[str, Any] = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
    if len(done_langs) == len(SPARSE5):
        print(f"[Track 8C / {tag}] Already complete ({len(done_langs)}/5 langs) -> {ckpt_path}", flush=True)
        return done_langs

    print(f"\n================ TRACK 8C LoRA SUITE [{tag}]: {model_id} ================", flush=True)
    units = json.loads((LADDER_DIR / "panel_100.json").read_text(encoding="utf-8"))
    by_lg_units: dict[str, list[dict]] = {}
    for u in units:
        by_lg_units.setdefault(u["lang"], []).append(u)

    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.config.use_cache = False
    lora_mods = inject_lora(model, r=16, alpha=32.0)
    eos = tok.eos_token or ""
    bs_gen = 4 if not is_qwen3 else 2
    print(f"  Injected {len(lora_mods)} LoRA modules ({sum(p.numel() for p in lora_params(lora_mods))/1e6:.2f}M trainable params)", flush=True)

    def render(msgs: list[dict[str, str]]) -> str:
        kw = {"tokenize": False, "add_generation_prompt": True}
        if is_qwen3:
            kw["enable_thinking"] = False
        return tok.apply_chat_template(msgs, **kw)

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"

    for code, fname, lname, script in SPARSE5:
        if code in done_langs:
            print(f"  [{tag}/{code}] already cached, skipping.", flush=True)
            continue

        t_lg = time.time()
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        eval_u = by_lg_units[code]
        excl_idxs = {u["index"] + d for u in eval_u for d in range(-5, 6)}

        all_disjoint = [
            {"index": i, "source": pair.source_lines[i], "gold": pair.target_lines[i]}
            for i in pair.valid_indices
            if i not in excl_idxs and 6 <= len(pair.source_lines[i].split()) <= 34
        ]
        rng = random.Random(12345)
        perm = list(all_disjoint)
        rng.shuffle(perm)
        val_50 = perm[:50]
        val_200 = perm[:200]
        val_1000 = perm[:min(1000, len(perm) - 100)]
        unlabeled_80 = [r["source"] for r in perm[-80:]]

        def make_retriever(pool_rows: list[dict[str, str]]):
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1 if len(pool_rows) < 80 else 2, max_features=20000)
            Xs = vec.fit_transform([r["source"] for r in pool_rows])

            def get_exs_str(src: str, skip_exact: bool = False) -> list[dict[str, str]]:
                sims = (Xs @ vec.transform([src]).T).toarray().ravel()
                order = np.argsort(sims)[::-1]
                out = []
                for j in order:
                    if skip_exact and pool_rows[int(j)]["source"] == src:
                        continue
                    out.append(pool_rows[int(j)])
                    if len(out) >= 4:
                        break
                return out
            return get_exs_str

        sc_50 = FastIsomorphismScorerV12(val_50, fit_cal=True, index_cap=None, lexical_rows=val_50)
        sc_200 = FastIsomorphismScorerV12(val_200, fit_cal=True, index_cap=None, lexical_rows=val_200)
        sc_1000 = FastIsomorphismScorerV12(val_1000, fit_cal=True, index_cap=1000, lexical_rows=val_1000)
        ret_50 = make_retriever(val_50)
        ret_200 = make_retriever(val_200)
        ret_1000 = make_retriever(val_1000)

        lg_res: dict[str, Any] = {}

        # === M=50: Apples-to-Apples Base(M=50) vs R1 Pure Self-Play ReST-EM (0 extra gold!) ===
        reset_all_lora(lora_mods)
        set_lora_enabled(lora_mods, False)
        model.config.use_cache = True
        lg_res["base_m50"] = evaluate_on_lang(model, tok, eval_u, render, sc_50, lambda u: ret_50(u["source"]), script, device, do_bo8=True)
        sp_50 = generate_selfplay_rest_pairs(model, tok, unlabeled_80, lname, script, render, sc_50, ret_50, device, k_draws=6, bs_gen=bs_gen)
        model.config.use_cache = False
        t_r1, l1a, l1b = train_sft_lora(model, tok, lora_mods, sp_50, epochs=2, lr=5e-5, grad_accum=4, device=device)
        model.config.use_cache = True
        lg_res["r1_rest_m50"] = evaluate_on_lang(model, tok, eval_u, render, sc_50, lambda u: ret_50(u["source"]), script, device, do_bo8=True)
        lg_res["r1_rest_m50"].update({"n_pairs": len(sp_50), "train_s": round(t_r1, 1)})
        print(
            f"  [{tag}/{code}] M=50  Base Grd={lg_res['base_m50']['greedy']:.2f} Bo8={lg_res['base_m50']['prod_bo8']:.2f} "
            f"--> R1 ReST-EM({len(sp_50)}w,{t_r1:.0f}s,{l1a:.2f}->{l1b:.2f}): Grd={lg_res['r1_rest_m50']['greedy']:.2f} Bo8={lg_res['r1_rest_m50']['prod_bo8']:.2f}",
            flush=True,
        )

        # === M=200: Apples-to-Apples Base(M=200) vs R2 SFT(M=200) vs R3 SFT(M=200)+SelfPlay ReST-EM ===
        reset_all_lora(lora_mods)
        set_lora_enabled(lora_mods, False)
        model.config.use_cache = True
        lg_res["base_m200"] = evaluate_on_lang(model, tok, eval_u, render, sc_200, lambda u: ret_200(u["source"]), script, device, do_bo8=True)

        sft_200_data = [
            (
                render(build_prompt_msgs(r["source"], lname, script, ret_200(r["source"], skip_exact=True), format_glossary_hints(extract_verse_glossary(sc_200, r["source"], max_terms=8)))),
                f"<translation>{r['gold']}</translation>{eos}",
            )
            for r in val_200
        ]
        model.config.use_cache = False
        t_r2, l2a, l2b = train_sft_lora(model, tok, lora_mods, sft_200_data, epochs=2, lr=8e-5, grad_accum=4, device=device)
        model.config.use_cache = True
        lg_res["r2_sft_m200"] = evaluate_on_lang(model, tok, eval_u, render, sc_200, lambda u: ret_200(u["source"]), script, device, do_bo8=True)
        lg_res["r2_sft_m200"]["train_s"] = round(t_r2, 1)

        # R3: SFT(M=200) + Self-Play ReST-EM on 80 untranslated verses (mixed with 25% replay of M=200 gold to stay anchored!)
        set_lora_enabled(lora_mods, True)
        sp_200 = generate_selfplay_rest_pairs(model, tok, unlabeled_80, lname, script, render, sc_200, ret_200, device, k_draws=6, bs_gen=bs_gen)
        mix_r3 = sp_200 + sft_200_data[:50]
        model.config.use_cache = False
        t_r3, l3a, l3b = train_sft_lora(model, tok, lora_mods, mix_r3, epochs=1, lr=4e-5, grad_accum=4, device=device)
        model.config.use_cache = True
        lg_res["r3_sft200_rest"] = evaluate_on_lang(model, tok, eval_u, render, sc_200, lambda u: ret_200(u["source"]), script, device, do_bo8=True)
        lg_res["r3_sft200_rest"].update({"n_pairs": len(sp_200), "train_s": round(t_r3, 1)})
        print(
            f"  [{tag}/{code}] M=200 Base Grd={lg_res['base_m200']['greedy']:.2f} "
            f"--> R2 SFT({t_r2:.0f}s,{l2a:.2f}->{l2b:.2f}): Grd={lg_res['r2_sft_m200']['greedy']:.2f} Bo8={lg_res['r2_sft_m200']['prod_bo8']:.2f} "
            f"--> R3 +ReST({len(sp_200)}w): Grd={lg_res['r3_sft200_rest']['greedy']:.2f} Bo8={lg_res['r3_sft200_rest']['prod_bo8']:.2f}",
            flush=True,
        )

        # === M=1000: Apples-to-Apples Base(M=1000) vs R4 SFT(M=1000) + Full-Corpus Retrieval Eval ===
        reset_all_lora(lora_mods)
        set_lora_enabled(lora_mods, False)
        model.config.use_cache = True
        lg_res["base_m1000"] = evaluate_on_lang(model, tok, eval_u, render, sc_1000, lambda u: ret_1000(u["source"]), script, device, do_bo8=True)

        sft_1000_data = [
            (
                render(build_prompt_msgs(r["source"], lname, script, ret_1000(r["source"], skip_exact=True), format_glossary_hints(extract_verse_glossary(sc_1000, r["source"], max_terms=8)))),
                f"<translation>{r['gold']}</translation>{eos}",
            )
            for r in val_1000
        ]
        model.config.use_cache = False
        t_r4, l4a, l4b = train_sft_lora(model, tok, lora_mods, sft_1000_data, epochs=2, lr=1e-4, grad_accum=4, device=device)
        model.config.use_cache = True
        lg_res["r4_sft_m1000"] = evaluate_on_lang(model, tok, eval_u, render, sc_1000, lambda u: ret_1000(u["source"]), script, device, do_bo8=True)
        lg_res["r4_sft_m1000"]["train_s"] = round(t_r4, 1)
        # Also eval R4 with exact panel_100 full-corpus retrieved top-4 examples (apples-to-apples vs 27B/Gemma-4!)
        lg_res["r4_sft_m1000_fullret"] = evaluate_on_lang(model, tok, eval_u, render, sc_1000, lambda u: u["examples"][:4], script, device, do_bo8=True)
        print(
            f"  [{tag}/{code}] M=1000 Base Grd={lg_res['base_m1000']['greedy']:.2f} "
            f"--> R4 SFT({t_r4:.0f}s,{l4a:.2f}->{l4b:.2f}): Grd={lg_res['r4_sft_m1000']['greedy']:.2f} Bo8={lg_res['r4_sft_m1000']['prod_bo8']:.2f} "
            f"| FullRet Grd={lg_res['r4_sft_m1000_fullret']['greedy']:.2f} Bo8={lg_res['r4_sft_m1000_fullret']['prod_bo8']:.2f} ({time.time()-t_lg:.0f}s)",
            flush=True,
        )

        done_langs[code] = lg_res
        ckpt_path.write_text(json.dumps(done_langs, indent=2), encoding="utf-8")

    del model, tok, lora_mods
    gc.collect()
    torch.cuda.empty_cache()
    return done_langs


def main():
    r_15b = run_model_lora_suite("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b", is_qwen3=False)
    r_4b = run_model_lora_suite("Qwen/Qwen3-4B", "qwen3-4b", is_qwen3=True)

    print("\n" + "=" * 118)
    print("TRACK 8C SUMMARY: PROJECT-ADAPTED SMALL LOCAL MODELS (1.5B & 4B) — 5 SPARSE FLORES-ABSENT LANGUAGES (panel_100.json)")
    print("Reference Ceilings on EXACT SAME 100 Verses: Qwen3.8-27B Greedy=40.04 | Gemma-4-26B-A4B Greedy=40.43 | 27B Prod MBR=42.41")
    print("=" * 118)
    print(f"{'Model & Regime':48s} | {'Greedy (1x)':>11s} | {'Prod Bo8':>9s} | {'vs 27B Grd':>10s} | {'Avg Train':>9s}")
    print("-" * 118)

    summary = {}
    regimes = [
        ("base_m50", "Base (M=50 retrieval)"),
        ("r1_rest_m50", "R1: Pure Self-Play ReST-EM (M=50, 0 extra gold)"),
        ("base_m200", "Base (M=200 retrieval)"),
        ("r2_sft_m200", "R2: Project SFT LoRA (M=200)"),
        ("r3_sft200_rest", "R3: SFT(M=200) + Self-Play ReST-EM"),
        ("base_m1000", "Base (M=1000 retrieval)"),
        ("r4_sft_m1000", "R4: Project SFT LoRA (M=1000)"),
        ("r4_sft_m1000_fullret", "R4: Project SFT(M=1000) + Full Retrieval"),
    ]
    for m_label, res in [("Qwen2.5-1.5B (1.5B)", r_15b), ("Qwen3-4B (4B)", r_4b)]:
        summary[m_label] = {}
        for rk, rname in regimes:
            g = float(np.mean([res[lg][rk]["greedy"] for lg in res]))
            b = float(np.mean([res[lg][rk]["prod_bo8"] for lg in res]))
            ts = float(np.mean([res[lg][rk].get("train_s", 0.0) for lg in res]))
            summary[m_label][rk] = {"greedy": g, "prod_bo8": b, "avg_train_s": ts, "per_lang": {lg: res[lg][rk] for lg in res}}
            row = f"{m_label} | {rname}"
            print(f"{row:48s} | {g:11.2f} | {b:9.2f} | {g - 40.04:+10.2f} | {ts:7.1f}s")

    (OUT_DIR / "track8c_lora_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment({
        "track": "track8c_small_model_lora_dpo_sft",
        "name": "project_lora_selfplay_dpo_and_sft_15b_4b_v2",
        "summary": {m: {rk: {"greedy": v["greedy"], "prod_bo8": v["prod_bo8"], "train_s": v["avg_train_s"]} for rk, v in d.items()} for m, d in summary.items()},
    })
    print(f"\nSaved Track 8C summary -> {OUT_DIR / 'track8c_lora_summary.json'} & logged to ledger.jsonl")


if __name__ == "__main__":
    main()
