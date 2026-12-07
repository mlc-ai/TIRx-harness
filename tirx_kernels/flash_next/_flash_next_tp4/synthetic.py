# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Deterministic TP shards for the full 48-layer Flash-Next target model."""

import hashlib
import math

import torch

from .runtime.model import FlashNextConfig


def config():
    return FlashNextConfig(
        dict(
            hidden_size=2560,
            num_hidden_layers=48,
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ]
            * 12,
            vocab_size=248320,
            rms_norm_eps=1e-6,
            hc_count=4,
            hc_lowrank=320,
            num_attention_heads=24,
            num_key_value_heads=2,
            head_dim=256,
            rope_parameters={
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_section": [11, 11, 10],
            },
            max_position_embeddings=4096,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=128,
            indexer_budget=2048,
            indexer_compress_ratio=4,
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            num_experts=512,
            num_experts_per_tok=10,
            moe_intermediate_size=640,
            shared_expert_intermediate_size=640,
            norm_topk_prob=True,
            ple_layer_ids=[2],
            ngram_size=3,
            heads_per_ngram=8,
            ple_embed_dim=2560,
            ple_conv_kernel_size=4,
            eos_token_id=248044,
        )
    )


def weights(cfg, rank, device, seed=139):
    """Replicas use identical seeds. TP and replicated-KV shards have separate keys."""
    out = {}

    def tensor(name, shape, shard=None, scale=None, bias=0.0, dtype=torch.bfloat16):
        tag = f"{seed}/{name}/{shard}".encode()
        rng = torch.Generator(device=device).manual_seed(
            int.from_bytes(hashlib.sha256(tag).digest()[:8], "little")
        )
        amp = scale if scale is not None else math.sqrt(3 / shape[-1])
        return torch.empty(shape, dtype=dtype, device=device).uniform_(
            bias - amp, bias + amp, generator=rng
        )

    def put(name, shape, **kw):
        out[name] = tensor(name, shape, **kw)

    h, hc, low = cfg.hidden, cfg.hc_hidden, cfg.hc_lowrank

    def connection(key, inject):
        put(key + ".norm", (hc,), scale=0.03)
        put(key + ".down", (low + (cfg.hc if inject else 0), hc))
        put(key + ".up", (hc, low))

    put("embed", (cfg.vocab, h), scale=0.2)
    put("lm_head", (cfg.vocab // 4, h), shard=rank)
    connection("mixer", False)
    kh = cfg.lin_k_heads // 4 * cfg.lin_k_dim
    vh = cfg.lin_v_heads // 4 * cfg.lin_v_dim
    for i in range(cfg.num_layers):
        key = f"L{i}."
        connection(key + "ahc", True)
        connection(key + "mhc", True)
        if cfg.is_attention(i):
            hd, q = cfg.head_dim, cfg.heads // 4 * cfg.head_dim
            out[key + "in_proj"] = torch.cat(
                [
                    tensor(key + "query", (2 * q, h), rank),
                    tensor(key + "key", (hd, h), rank // 2),
                    tensor(key + "value", (hd, h), rank // 2),
                    tensor(key + "index", ((cfg.idx_heads + cfg.idx_kv_heads) * cfg.idx_dim, h)),
                ]
            )
            for suffix, dim in (
                ("q_norm", hd),
                ("k_norm", hd),
                ("iq_norm", cfg.idx_dim),
                ("ik_norm", cfg.idx_dim),
            ):
                put(key + suffix, (dim,), scale=0.03)
            put(key + "o_proj", (h, q), shard=rank)
        else:
            n = cfg.lin_v_heads // 4
            put(key + "in_proj", (2 * kh + 2 * vh + 2 * n, h), shard=rank)
            put(key + "conv_w", (2 * kh + vh, cfg.conv_kernel), shard=rank)
            for suffix in ("A_log", "dt_bias"):
                put(key + suffix, (n,), shard=rank, scale=0.1, dtype=torch.float32)
            put(key + "gnorm", (cfg.lin_v_dim,), scale=0.03, bias=1)
            put(key + "out_proj", (h, vh), shard=rank)
        inter = cfg.moe_inter // 4
        shared = cfg.shared_inter // 4
        put(key + "router", (cfg.experts, h))
        put(key + "w13", (cfg.experts, 2 * inter, h), shard=rank)
        put(key + "w2", (cfg.experts, h, inter), shard=rank, scale=math.sqrt(3 / cfg.moe_inter))
        put(key + "sw13", (2 * shared, h), shard=rank)
        put(key + "sw2", (h, shared), shard=rank)
        put(key + "sgate", (1, h))
    put("ple.kv_proj", (hc + h, cfg.ple_dim))
    for suffix in ("norm_query", "norm_key", "norm_conv"):
        put("ple." + suffix, (hc,), scale=0.03)
    put("ple.conv_w", (hc, cfg.ple_kernel))
    heads = (cfg.ngram - 1) * cfg.heads_per_ngram
    # A compact synthetic vocabulary keeps the actual hash, sharding and lookup operations.
    buckets = 257
    rows = heads * buckets // 4
    put("ple.table", (rows, cfg.ple_dim // heads), shard=rank, scale=0.2)
    out["ple.multipliers"] = torch.tensor([1, 257, 65537], device=device, dtype=torch.int64)
    out["ple.head_sizes"] = torch.full((heads,), buckets, device=device, dtype=torch.int64)
    out["ple.head_offsets"] = torch.arange(heads, device=device, dtype=torch.int64) * buckets
    out["__meta__.ple_table_start"] = rank * rows
    out["__meta__.ple_table_rows"] = rows
    return out
