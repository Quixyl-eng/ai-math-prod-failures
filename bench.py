#!/usr/bin/env python3
"""
Reproducible benchmark for Article 3 (Back to Basics):
4 silent numerical & memory failures under the hood of PyTorch / LLM inference:
  1. FP16 overflow (> 65504 -> inf -> NaN) & BF16 mantissa absorption (vs Kahan & FP32 master)
  2. Naive softmax exp(x)/sum(exp(x)) -> NaN & cross-entropy -log(0) -> inf vs log-sum-exp
  3. KV-cache memory explosion: exact formula + real PyTorch BF16 RSS allocation + MHA/GQA/MQA
  4. Attention logit scaling 1/sqrt(d_k): softmax entropy collapse & gradient vanishing
"""
import gc
import json
import math
import os
import platform
import time
import torch
import torch.nn.functional as F

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(BASE_DIR, "results.json")


def get_rss_mb() -> float:
    with open("/proc/self/status", "r", encoding="utf8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def exp1_fp16_overflow_and_bf16_absorption():
    torch.manual_seed(42)

    x_fp32 = torch.full((1024,), 8.5, dtype=torch.float32)
    dot_fp32 = float(torch.dot(x_fp32, x_fp32))
    x_fp16 = x_fp32.to(torch.float16)
    dot_fp16 = float(torch.dot(x_fp16, x_fp16))
    norm_fp16 = float((dot_fp16 / dot_fp16) if math.isinf(dot_fp16) else 1.0)
    x_bf16 = x_fp32.to(torch.bfloat16)
    dot_bf16 = float(torch.dot(x_bf16, x_bf16))

    absorption_cases = []
    for delta, n_steps in [(0.01, 100_000), (0.001, 100_000)]:
        true_sum = delta * n_steps

        acc_bf16 = torch.tensor(0.0, dtype=torch.bfloat16)
        d_bf16 = torch.tensor(delta, dtype=torch.bfloat16)
        stall_step_bf16 = None
        for step in range(1, n_steps + 1):
            nxt = acc_bf16 + d_bf16
            if stall_step_bf16 is None and nxt.item() == acc_bf16.item():
                stall_step_bf16 = step
                break
            acc_bf16 = nxt

        acc_fp16 = torch.tensor(0.0, dtype=torch.float16)
        d_fp16 = torch.tensor(delta, dtype=torch.float16)
        stall_step_fp16 = None
        for step in range(1, n_steps + 1):
            nxt = acc_fp16 + d_fp16
            if stall_step_fp16 is None and nxt.item() == acc_fp16.item():
                stall_step_fp16 = step
                break
            acc_fp16 = nxt

        k_sum = torch.tensor(0.0, dtype=torch.bfloat16)
        k_c = torch.tensor(0.0, dtype=torch.bfloat16)
        for _ in range(n_steps):
            y = d_bf16 - k_c
            t = k_sum + y
            k_c = (t - k_sum) - y
            k_sum = t

        acc_fp32_master = torch.full((n_steps,), delta, dtype=torch.bfloat16).to(torch.float32).sum()
        acc_fp32_pure = torch.full((n_steps,), delta, dtype=torch.float32).sum()

        absorption_cases.append({
            "delta": delta,
            "n_steps": n_steps,
            "true_sum": true_sum,
            "delta_in_bf16": round(float(d_bf16.item()), 6),
            "bf16_naive_final": round(float(acc_bf16.item()), 4),
            "bf16_stall_step": stall_step_bf16,
            "bf16_rel_error_pct": round(abs(float(acc_bf16.item()) - true_sum) / true_sum * 100.0, 2),
            "fp16_naive_final": round(float(acc_fp16.item()), 4),
            "fp16_stall_step": stall_step_fp16,
            "fp16_rel_error_pct": round(abs(float(acc_fp16.item()) - true_sum) / true_sum * 100.0, 2),
            "bf16_kahan_final": round(float(k_sum.item()), 4),
            "bf16_kahan_rel_error_pct": round(abs(float(k_sum.item()) - true_sum) / true_sum * 100.0, 2),
            "fp32_master_of_bf16_final": round(float(acc_fp32_master.item()), 4),
            "fp32_master_rel_error_pct": round(abs(float(acc_fp32_master.item()) - true_sum) / true_sum * 100.0, 2),
            "fp32_pure_final": round(float(acc_fp32_pure.item()), 4),
        })

    return {
        "fp16_max_finite": float(torch.finfo(torch.float16).max),
        "bf16_eps": float(torch.finfo(torch.bfloat16).eps),
        "fp16_eps": float(torch.finfo(torch.float16).eps),
        "fp32_eps": float(torch.finfo(torch.float32).eps),
        "dot_1024_x_8_5": {
            "fp32": dot_fp32,
            "fp16": "inf" if math.isinf(dot_fp16) else dot_fp16,
            "fp16_div_self": "nan" if math.isnan(norm_fp16) else norm_fp16,
            "bf16": dot_bf16,
        },
        "mantissa_absorption": absorption_cases,
    }


def exp2_softmax_and_logsumexp():
    def naive_softmax(x):
        ex = torch.exp(x)
        return ex / ex.sum(dim=-1, keepdim=True)

    def stable_softmax(x):
        xm = x - x.max(dim=-1, keepdim=True).values
        ex = torch.exp(xm)
        return ex / ex.sum(dim=-1, keepdim=True)

    x16 = torch.tensor([12.0, 11.0, 10.0], dtype=torch.float16)
    ns16 = naive_softmax(x16)
    ss16 = stable_softmax(x16)
    ref16 = F.softmax(x16.to(torch.float64), dim=-1)

    x32 = torch.tensor([90.0, 89.0, 88.0], dtype=torch.float32)
    ns32 = naive_softmax(x32)
    ss32 = stable_softmax(x32)
    ref32 = F.softmax(x32.to(torch.float64), dim=-1)

    ce_logits = torch.tensor([0.0, 110.0], dtype=torch.float32)
    p0 = float(stable_softmax(ce_logits)[0].item())
    naive_nll = float(-torch.log(stable_softmax(ce_logits)[0]).item())
    lse_nll = float(-F.log_softmax(ce_logits, dim=-1)[0].item())

    return {
        "fp16_exp_overflow_threshold": round(math.log(65504.0), 3),
        "fp32_exp_overflow_threshold": round(math.log(float(torch.finfo(torch.float32).max)), 3),
        "fp16_logits_12_11_10": {
            "naive_has_nan": bool(torch.isnan(ns16).any().item()),
            "naive_vals": [str(v) for v in ns16.tolist()],
            "stable_vals": [round(float(v), 5) for v in ss16.tolist()],
            "fp64_ref": [round(float(v), 5) for v in ref16.tolist()],
        },
        "fp32_logits_90_89_88": {
            "naive_has_nan": bool(torch.isnan(ns32).any().item()),
            "naive_vals": [str(v) for v in ns32.tolist()],
            "stable_vals": [round(float(v), 5) for v in ss32.tolist()],
            "fp64_ref": [round(float(v), 5) for v in ref32.tolist()],
        },
        "cross_entropy_underflow_logits_0_110": {
            "stable_softmax_p0": p0,
            "naive_neg_log_softmax": "inf" if math.isinf(naive_nll) else naive_nll,
            "log_softmax_nll": round(lse_nll, 5),
        },
    }


def exp3_kv_cache_explosion():
    n_layers = 32
    d_head = 128
    bpe = 2

    def kv_bytes(n_kv_heads, seq_len, batch):
        return 2 * n_layers * n_kv_heads * d_head * seq_len * batch * bpe

    table = []
    for seq_len in (512, 2048, 8192, 32768):
        for batch in (1, 4, 8, 16):
            table.append({
                "seq_len": seq_len,
                "batch": batch,
                "mha_32h_gib": round(kv_bytes(32, seq_len, batch) / (1024**3), 3),
                "gqa_8h_gib": round(kv_bytes(8, seq_len, batch) / (1024**3), 3),
                "mqa_1h_gib": round(kv_bytes(1, seq_len, batch) / (1024**3), 3),
            })

    real_allocs = []
    configs = [
        ("MHA (32 KV heads)", 32, 2048, 1),
        ("MHA (32 KV heads)", 32, 4096, 1),
        ("GQA-4x (8 KV heads, Llama-3-8B)", 8, 8192, 1),
        ("GQA-4x (8 KV heads, Llama-3-8B)", 8, 8192, 2),
        ("MQA (1 KV head)", 1, 32768, 2),
    ]
    for label, n_kv, seq_len, batch in configs:
        gc.collect()
        rss_before = get_rss_mb()
        t0 = time.perf_counter()
        k = torch.empty((n_layers, batch, n_kv, seq_len, d_head), dtype=torch.bfloat16)
        v = torch.empty((n_layers, batch, n_kv, seq_len, d_head), dtype=torch.bfloat16)
        k.zero_()
        v.zero_()
        alloc_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        rss_after = get_rss_mb()
        theo_mb = round(kv_bytes(n_kv, seq_len, batch) / (1024**2), 1)
        real_allocs.append({
            "arch": label,
            "n_kv_heads": n_kv,
            "seq_len": seq_len,
            "batch": batch,
            "theoretical_mib": theo_mb,
            "measured_rss_delta_mib": round(rss_after - rss_before, 1),
            "alloc_touch_ms": alloc_ms,
        })
        del k, v
        gc.collect()

    return {
        "model_geometry": {"n_layers": n_layers, "d_head": d_head, "dtype": "bfloat16", "weights_8b_bf16_gib": 14.9},
        "theoretical_grid": table,
        "real_pytorch_allocations": real_allocs,
    }


def exp4_attention_scaling_entropy_and_grad():
    seq_len = 64
    max_entropy_bits = math.log2(seq_len)
    rows = []

    for dk in (16, 64, 128, 256, 512, 1024):
        torch.manual_seed(123)
        q_raw = torch.randn(seq_len, dk, dtype=torch.float32)
        k_raw = torch.randn(seq_len, dk, dtype=torch.float32)
        v_raw = torch.randn(seq_len, dk, dtype=torch.float32)
        target = torch.randn(seq_len, dk, dtype=torch.float32)

        def probe(scaled: bool):
            q = q_raw.clone().detach().requires_grad_(True)
            k = k_raw.clone().detach().requires_grad_(True)
            scores = q @ k.T
            if scaled:
                scores = scores / math.sqrt(dk)
            scores.retain_grad()
            var = float(scores.var().item())
            probs = F.softmax(scores, dim=-1)
            max_w = float(probs.max(dim=-1).values.mean().item())
            p_clamped = probs.clamp(min=1e-30)
            ent_bits = float(-(probs * torch.log2(p_clamped)).sum(dim=-1).mean().item())
            out = probs @ v_raw
            loss = F.mse_loss(out, target)
            loss.backward()
            row_grad_q = q.grad.norm(dim=-1)
            row_grad_s = scores.grad.norm(dim=-1)
            dead_rows_pct = float((row_grad_s < 1e-5).float().mean().item() * 100.0)
            return {
                "score_var": round(var, 2),
                "mean_max_weight": round(max_w, 4),
                "entropy_bits": round(ent_bits, 3),
                "median_grad_scores_norm": float(row_grad_s.median().item()),
                "median_grad_q_norm": float(row_grad_q.median().item()),
                "dead_softmax_rows_pct": round(dead_rows_pct, 1),
            }

        u = probe(scaled=False)
        s = probe(scaled=True)
        rows.append({
            "d_k": dk,
            "unscaled": u,
            "scaled": s,
            "median_grad_scores_ratio": round(s["median_grad_scores_norm"] / max(u["median_grad_scores_norm"], 1e-30), 1),
        })

    return {
        "seq_len": seq_len,
        "uniform_entropy_bits": round(max_entropy_bits, 3),
        "rows": rows,
    }


def main():
    t0 = time.perf_counter()
    r1 = exp1_fp16_overflow_and_bf16_absorption()
    r2 = exp2_softmax_and_logsumexp()
    r3 = exp3_kv_cache_explosion()
    r4 = exp4_attention_scaling_entropy_and_grad()
    out = {
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cpu_count": os.cpu_count(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "exp1_fp16_bf16": r1,
        "exp2_softmax": r2,
        "exp3_kv_cache": r3,
        "exp4_attention_scaling": r4,
    }
    with open(OUT_PATH, "w", encoding="utf8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
