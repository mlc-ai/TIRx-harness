# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next model."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import vllm_gdn as VG
from . import vllm_gdn_mtp as VGM
from . import vllm_hc as VH
from . import vllm_moe as VM
from . import vllm_ple as VP
from . import vllm_qsa as VQ
from . import cublas131 as C131

_GDN_DECODE = __import__("os").environ.get("FLASH_NEXT_GDN_DECODE", "vllm")

_GDN_MTP = __import__("os").environ.get("FLASH_NEXT_GDN_MTP", "vllm")

_AR_ORDER = __import__("os").environ.get("FLASH_NEXT_AR_ORDER", "rank")

_HC_IMPL = __import__("os").environ.get("FLASH_NEXT_HC", "vllm")
_PLE_IMPL = __import__("os").environ.get("FLASH_NEXT_PLE", "vllm")
_MOE_COMBINE = __import__("os").environ.get("FLASH_NEXT_MOE_COMBINE", "vllm")

_MOE_IMPL = __import__("os").environ.get("FLASH_NEXT_MOE", "vllm")

_QSA_IMPL = __import__("os").environ.get("FLASH_NEXT_QSA", "vllm")

_GEMM_PAD = __import__("os").environ.get("FLASH_NEXT_GEMM_PAD", "vllm")

_GEMM = __import__("os").environ.get("FLASH_NEXT_GEMM", "cublas131")
_PAD_RULES = {(4120, 2560): 32, (4096, 2560): 32, (4224, 2560): 32, (2560, 1536): 32, (12800, 2560): 8}
_FLA_MIN_Q = int(__import__("os").environ.get("FLASH_NEXT_FLA_MIN_Q", "33"))
_MOE_SORT_MIN_T = int(__import__("os").environ.get("FLASH_NEXT_MOE_SORT_MIN_T", "65"))
BF16 = torch.bfloat16
F32 = torch.float32

class FlashNextConfig:

    def __init__(self, text: dict):
        self.raw = dict(text)
        g = text.get
        self.hidden = int(g("hidden_size"))
        self.num_layers = int(g("num_hidden_layers"))
        self.layer_types = list(g("layer_types"))
        self.vocab = int(g("vocab_size"))
        self.eps = float(g("rms_norm_eps"))
        self.hc = int(g("hc_count"))
        self.hc_lowrank = int(g("hc_lowrank"))
        self.heads = int(g("num_attention_heads"))
        self.kv_heads = int(g("num_key_value_heads"))
        self.head_dim = int(g("head_dim"))
        rope = g("rope_parameters") or {}
        self.rope_theta = float(rope.get("rope_theta", g("rope_theta", 10000.0)))
        self.partial_rotary = float(rope.get("partial_rotary_factor", g("partial_rotary_factor", 1.0)))
        self.rotary_dim = int(self.head_dim * self.partial_rotary)
        self.mrope_section = tuple(int(v) for v in (rope.get("mrope_section") or ()))
        self.max_pos = int(g("max_position_embeddings"))
        self.idx_heads = int(g("indexer_n_heads"))
        self.idx_kv_heads = int(g("indexer_kv_heads"))
        self.idx_dim = int(g("indexer_head_dim"))
        self.idx_budget = int(g("indexer_budget"))
        self.idx_ratio = int(g("indexer_compress_ratio"))
        self.lin_k_heads = int(g("linear_num_key_heads"))
        self.lin_v_heads = int(g("linear_num_value_heads"))
        self.lin_k_dim = int(g("linear_key_head_dim"))
        self.lin_v_dim = int(g("linear_value_head_dim"))
        self.conv_kernel = int(g("linear_conv_kernel_dim"))
        self.experts = int(g("num_experts"))
        self.topk = int(g("num_experts_per_tok"))
        self.moe_inter = int(g("moe_intermediate_size"))
        self.shared_inter = int(g("shared_expert_intermediate_size"))
        self.norm_topk = bool(g("norm_topk_prob", True))
        self.ple_layer_ids = list(g("ple_layer_ids") or [])
        self.ngram = int(g("ngram_size"))
        self.heads_per_ngram = int(g("heads_per_ngram"))
        self.ple_dim = int(g("ple_embed_dim"))
        self.ple_kernel = int(g("ple_conv_kernel_size"))
        eos = g("eos_token_id")
        self.eos = int(eos[0] if isinstance(eos, list) else eos)

        self.hc_hidden = self.hc * self.hidden
        self.ple_layers = [i - 1 for i in self.ple_layer_ids]
        self.ple_state_len = (self.ple_kernel - 1) * self.ngram
        self.ngram_ctx = self.ngram - 1

    def is_attention(self, i: int) -> bool:
        return self.layer_types[i] != "linear_attention"

GROUP_PLE = 3
GROUP_RAW = 4
GROUP_ATTN = 5

def gdn_group(layer: int) -> int:
    return layer % 4

def gemma_rms(x: torch.Tensor, w: torch.Tensor, eps: float, groups: int = 1) -> torch.Tensor:

    shape = x.shape
    xf = x.float().reshape(*shape[:-1], groups, shape[-1] // groups)
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)

    y = (y.double() * w.double().reshape(groups, -1) + y.double()).float()
    return y.reshape(shape).to(BF16)

def linear(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    if (_GEMM == "cublas131" and x.dim() == 2 and x.dtype == BF16 and w.dtype == BF16 and w.dim() == 2
            and w.is_contiguous() and x.is_cuda):
        return C131.linear(x, w)
    if _GEMM_PAD == "vllm" and x.dim() == 2:
        p = _PAD_RULES.get(tuple(w.shape))
        m = x.shape[0]
        if p and m < p:
            xp = x.new_zeros(p, x.shape[1])
            xp[:m] = x
            return F.linear(xp, w)[:m]
    return F.linear(x, w)

class RopeCache:

    def __init__(self, cfg: FlashNextConfig, device, max_pos: int | None = None):
        rd = cfg.rotary_dim
        n = int(max_pos or cfg.max_pos)
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, rd, 2, dtype=F32, device=device) / rd))
        t = torch.arange(n, dtype=F32, device=device)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        self.cos = freqs.cos().to(BF16)
        self.sin = freqs.sin().to(BF16)
        self.rotary_dim = rd

    def apply(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:

        rd = self.rotary_dim
        half = rd // 2
        cos = self.cos[pos].float()[:, None, :]
        sin = self.sin[pos].float()[:, None, :]
        x1 = x[..., :half].float()
        x2 = x[..., half:rd].float()
        o1 = x1 * cos - x2 * sin
        o2 = x2 * cos + x1 * sin
        return torch.cat([o1.to(BF16), o2.to(BF16), x[..., rd:]], -1)

def hc_combine(res: torch.Tensor, block: torch.Tensor, inj: torch.Tensor | None, hc: int) -> torch.Tensor:
    t = res.shape[0]
    r = res.view(t, hc, -1).float()
    b = block.float()[:, None, :]
    if inj is None:
        out = r + b
    else:
        w = 2.0 * torch.sigmoid(inj.float() / hc)
        out = torch.addcmul(r, b, w[:, :, None])
    return out.to(BF16).view(t, -1)

def hc_mix(x: torch.Tensor, W: dict, key: str, cfg: FlashNextConfig, combine: bool = True):

    hc = cfg.hc
    xn = gemma_rms(x, W[key + ".norm"], cfg.eps, groups=hc)
    acc = linear(xn, W[key + ".down"])
    lr = acc[:, : cfg.hc_lowrank].float() / hc
    lr = (lr * torch.sigmoid(lr)).to(BF16)
    inj = acc[:, cfg.hc_lowrank : cfg.hc_lowrank + hc] if combine else None
    gate = linear(lr, W[key + ".up"])
    t = x.shape[0]
    mixed = (torch.sigmoid(gate.float()) * xn.float()).view(t, hc, -1).sum(1) / hc
    return mixed.to(BF16), inj

class TP:
    def __init__(self, rank: int, world: int, group=None):
        self.rank, self.world, self.group = rank, world, group

    def all_reduce_bf16_partials(self, x: torch.Tensor) -> torch.Tensor:

        if self.world == 1:
            return x
        if _AR_ORDER == "nccl":
            y = x.float()
            dist.all_reduce(y, group=self.group)
            return y.to(BF16)
        g = torch.empty((self.world, *x.shape), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(g, x.contiguous(), group=self.group)
        acc = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
        for r in range(self.world):
            acc = acc + g[r].float()
        return acc.to(BF16)

    def all_reduce_exact(self, x: torch.Tensor) -> torch.Tensor:
        if self.world > 1:
            dist.all_reduce(x, group=self.group)
        return x

    def all_gather_last(self, x: torch.Tensor) -> torch.Tensor:
        if self.world == 1:
            return x
        out = torch.empty((self.world, *x.shape), dtype=x.dtype, device=x.device)
        dist.all_gather_into_tensor(out, x.contiguous(), group=self.group)
        return out.movedim(0, -2).reshape(*x.shape[:-1], self.world * x.shape[-1])

def _layer_name(i: int) -> str:
    return f"language_model.model.layers.{i}"

def view_names(cfg: FlashNextConfig) -> dict:

    names = {}
    for i in range(cfg.num_layers):
        base = "typed/" + _layer_name(i)
        if cfg.is_attention(i):
            names[(i, "raw")] = f"{base}.self_attn.indexer.raw_key_cache/0"
            names[(i, "cmp")] = f"{base}.self_attn.indexer.compressed_key_cache/0"
            names[(i, "kv")] = f"{base}.self_attn.attn/0"
        else:
            names[(i, "conv")] = f"{base}.linear_attn/0"
            names[(i, "ssm")] = f"{base}.linear_attn/1"
        if i in cfg.ple_layers:
            names[(i, "ple")] = f"{base}.ple/0"
    return names

def resolve_views(cfg: FlashNextConfig, cache: dict) -> dict:

    out = {}
    lookup = {}
    for k, v in cache.items():
        if not isinstance(v, torch.Tensor):
            continue
        short = k.replace("typed/", "").replace("language_model.model.", "").replace("model.", "")
        lookup[short] = v
        lookup[k] = v
    for key, name in view_names(cfg).items():
        short = name.replace("typed/", "").replace("language_model.model.", "")
        t = cache.get(name, lookup.get(name, lookup.get(short)))
        if t is None:
            raise KeyError(f"cache view {name} is missing")
        out[key] = t
    return out

class FlashNextRank:

    def __init__(self, cfg: FlashNextConfig, weights: dict, rank: int, world: int, device, group=None, max_pos=None):
        self.cfg = cfg
        self.W = weights
        self.tp = TP(rank, world, group)
        self.device = torch.device(device)
        self.rope = RopeCache(cfg, self.device, max_pos=max_pos)
        nh = cfg.heads // world
        self.local_heads = nh
        self.local_v_heads = cfg.lin_v_heads // world
        self.local_k_heads = cfg.lin_k_heads // world
        self.ple_start = int(weights.get("__meta__.ple_table_start", 0))
        self.ple_rows = int(weights.get("__meta__.ple_table_rows", 0))

    def _gdn_conv(self, i, x, st):

        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        kh, vh = self.local_k_heads, self.local_v_heads
        kd, vd = cfg.lin_k_dim, cfg.lin_v_dim
        conv_dim = 2 * kh * kd + vh * vd
        w_in = W[f"L{i}.in_proj"]
        if _GEMM == "cublas131":

            nq = conv_dim + vh * vd
            proj = torch.cat([linear(x, w_in[:nq]), linear(x, w_in[nq:])], -1)
        else:
            proj = linear(x, w_in)
        mixed = proj[:, :conv_dim]
        conv_view = st["views"][(i, "conv")]
        g = gdn_group(i)
        conv_slot = st["mamba_slot0"][g]
        width = cfg.conv_kernel - 1
        if _GDN_DECODE == "vllm" and st["has_initial"] is None and (Q == 1 or st["spec"]):

            conv_out = torch.empty(T, conv_dim, dtype=BF16, device=x.device)
            idx = conv_slot.to(torch.int32)
            wconv = W[f"L{i}.conv_w"].to(BF16).contiguous()
            if Q == 1 and not st["spec"]:
                VG.causal_conv1d_update(mixed, conv_view.transpose(-1, -2), wconv, "silu", conv_state_indices=idx,
                                        out=conv_out)
            else:
                VG.causal_conv1d_update(mixed, conv_view.transpose(-1, -2), wconv, "silu", conv_state_indices=idx,
                                        num_accepted_tokens=st["nacc32"], query_start_loc=st["qsl32"],
                                        max_query_len=Q, out=conv_out)
            return proj, conv_out

        off = st["conv_off"]
        state = conv_view[conv_slot]
        idx = off[:, None] + torch.arange(width, device=x.device)[None, :]
        prior = torch.gather(state, 1, idx[:, :, None].expand(B, width, conv_dim))
        if st["has_initial"] is not None:
            prior = prior * st["has_initial"][:, None, None].to(prior.dtype)
        seq = torch.cat([prior, mixed.view(B, Q, conv_dim)], 1)
        if _GDN_DECODE == "vllm":

            wb = W[f"L{i}.conv_w"].to(BF16)
            acc = torch.zeros(B, Q, conv_dim, dtype=torch.float32, device=x.device)
            for k in range(cfg.conv_kernel):
                acc = acc + (seq[:, k : k + Q] * wb[:, k]).float()
            conv_out = (acc / (1.0 + torch.exp(-acc))).to(BF16).view(T, conv_dim)
        else:
            w = W[f"L{i}.conv_w"].float()
            acc = seq[:, 0:Q].float() * w[:, 0]
            for k in range(1, cfg.conv_kernel):
                acc = acc + seq[:, k : k + Q].float() * w[:, k]
            conv_out = (acc * torch.sigmoid(acc)).to(BF16).view(T, conv_dim)
        keep = st["conv_keep"]
        conv_view[conv_slot, :keep] = seq[:, seq.shape[1] - keep :]
        return proj, conv_out

    def _gdn(self, i, x, st):
        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        kh, vh = self.local_k_heads, self.local_v_heads
        kd, vd = cfg.lin_k_dim, cfg.lin_v_dim
        conv_dim = 2 * kh * kd + vh * vd
        proj, conv_out = self._gdn_conv(i, x, st)
        z = proj[:, conv_dim : conv_dim + vh * vd]
        b = proj[:, conv_dim + vh * vd : conv_dim + vh * vd + vh]
        a = proj[:, conv_dim + vh * vd + vh :]
        ssm_view = st["views"][(i, "ssm")]
        g = gdn_group(i)
        if _GDN_DECODE == "vllm" and Q == 1 and not st["spec"] and st["has_initial"] is None:

            core = torch.empty(B, 1, vh, vd, dtype=BF16, device=x.device)
            VG.fused_recurrent_gated_delta_rule_packed_decode(
                conv_out, a, b, W[f"L{i}.A_log"].float().contiguous(), W[f"L{i}.dt_bias"].contiguous(), kd**-0.5,
                ssm_view, core, st["ssm_read"][g].to(torch.int32), use_qk_l2norm_in_kernel=True)
            return self._gdn_out(i, core.view(T, vh, vd), z, T, vh, vd, vllm_norm=True)
        if (_GDN_DECODE == "vllm" and _GDN_MTP == "vllm" and st["spec"] and st["has_initial"] is None
                and Q <= VGM.MAXT):

            y = torch.empty(T, vh, vd, dtype=BF16, device=x.device)
            VGM.fused_gdn_decode_post_conv_mtp(
                conv_out, a, b, W[f"L{i}.A_log"], W[f"L{i}.dt_bias"], st["ssm_idx32"][g], st["qsl32"], st["nacc32"],
                ssm_view, z.view(T, vh, vd), W[f"L{i}.gnorm"], y, kd**-0.5, cfg.eps, "sigmoid")
            part = linear(y.view(T, vh * vd), W[f"L{i}.out_proj"])
            return self.tp.all_reduce_bf16_partials(part)

        q = conv_out[:, : kh * kd].view(B, Q, kh, kd).float()
        k_ = conv_out[:, kh * kd : 2 * kh * kd].view(B, Q, kh, kd).float()
        v = conv_out[:, 2 * kh * kd :].view(B, Q, vh, vd).float()
        q = q * torch.rsqrt(q.square().sum(-1, keepdim=True) + 1e-6) * (kd**-0.5)
        k_ = k_ * torch.rsqrt(k_.square().sum(-1, keepdim=True) + 1e-6)
        rep = vh // kh
        q = q.repeat_interleave(rep, dim=2)
        k_ = k_.repeat_interleave(rep, dim=2)
        xg = a.float().view(B, Q, vh) + W[f"L{i}.dt_bias"]
        softplus = torch.where(xg <= 20.0, torch.log(1.0 + torch.exp(xg)), xg)
        glog = -torch.exp(W[f"L{i}.A_log"]) * softplus
        gdecay = torch.exp(glog)
        beta = torch.sigmoid(b.float().view(B, Q, vh))
        h = ssm_view[st["ssm_read"][g]].float()
        if st["has_initial"] is not None:
            h = h * st["has_initial"][:, None, None, None].to(h.dtype)
        if Q >= _FLA_MIN_Q and not st["ssm_write_all"]:

            from fla.ops.gated_delta_rule import chunk_gated_delta_rule

            o, h = chunk_gated_delta_rule(
                q.to(BF16), k_.to(BF16), v.to(BF16), glog, beta,
                scale=1.0, initial_state=h.contiguous(), output_final_state=True, state_v_first=True,
            )
            ssm_view[st["ssm_write"][g][:, 0]] = h
            core = o.to(BF16).view(T, vh, vd)
            return self._gdn_out(i, core, z, T, vh, vd)
        outs = []
        for t in range(Q):
            h = h * gdecay[:, t, :, None, None]
            kt = k_[:, t, :, None, :]
            vt = (v[:, t] - (h * kt).sum(-1)) * beta[:, t, :, None]
            h = h + vt[..., None] * kt
            outs.append((h * q[:, t, :, None, :]).sum(-1))
            if st["ssm_write_all"]:
                ssm_view[st["ssm_write"][g][:, t]] = h
        if not st["ssm_write_all"]:
            ssm_view[st["ssm_write"][g][:, 0]] = h
        core = torch.stack(outs, 1).to(BF16).view(T, vh, vd)
        return self._gdn_out(i, core, z, T, vh, vd)

    def _gdn_out(self, i, core, z, T, vh, vd, vllm_norm=False):
        cfg, W = self.cfg, self.W

        if vllm_norm:
            y = VG.rms_norm_gated(core.reshape(T * vh, vd), z.reshape(T * vh, vd), W[f"L{i}.gnorm"], cfg.eps,
                                  activation="sigmoid")
        else:
            cf = core.float()
            y = cf * torch.rsqrt(cf.square().mean(-1, keepdim=True) + cfg.eps) * W[f"L{i}.gnorm"].float()
            y = (y * torch.sigmoid(z.reshape(T, vh, vd).float())).to(BF16)
        part = linear(y.view(T, vh * vd), W[f"L{i}.out_proj"])
        return self.tp.all_reduce_bf16_partials(part)

    def _qsa_vllm(self, i, x, st):

        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        nh, hd = self.local_heads, cfg.head_dim
        ih, idim, ratio, budget = cfg.idx_heads, cfg.idx_dim, cfg.idx_ratio, cfg.idx_budget
        proj = linear(x, W[f"L{i}.in_proj"])
        o = nh * 2 * hd + 2 * hd
        qkv = proj[:, :o]
        iq = proj[:, o : o + ih * idim]
        raw = proj[:, o + ih * idim : o + (ih + 1) * idim]
        kv_view = st["views"][(i, "kv")]
        cmp4 = st["views"][(i, "cmp")]
        ring = st["views"][(i, "raw")][:, :, 0]
        cs = self.__dict__.get("_cos_sin")
        if cs is None:
            cs = self._cos_sin = torch.cat([self.rope.cos, self.rope.sin], -1).contiguous()
        q_idx = torch.empty(T, ih, idim, dtype=BF16, device=x.device)
        q, gate = VQ.qsa_prepare(
            iq, raw, st["pos3"] if cfg.mrope_section else st["logical_pos"], cs, W[f"L{i}.iq_norm"], W[f"L{i}.ik_norm"], cfg.eps, q_idx,
            ring, st["raw_slots"], st["raw_table32"], st["qsl32"], st["logical_pos"], cmp4[:, :, 0],
            st["cmp_slots"], st["k_work"], compress_ratio=ratio, mrope_section=cfg.mrope_section or None,
            rope_pos_offset=idim, main_qkv=qkv, main_q_norm_weight=W[f"L{i}.q_norm"],
            main_k_norm_weight=W[f"L{i}.k_norm"], main_eps=cfg.eps, main_kv_cache=kv_view.transpose(1, 2),
            main_slot_mapping=st["kv_slots"], main_k_scale=1.0, main_v_scale=1.0)
        blocks = torch.empty(T, budget // ratio, dtype=torch.int32, device=x.device)
        VQ.qsa_select_paged_decode(q_idx, cmp4, st["attn_table32"], st["visible32"], budget, ratio, Q, blocks)
        packed = torch.empty(T, budget + ratio, dtype=torch.int32, device=x.device)
        VQ.expand_qsa_block_indices(blocks, st["logical_pos"], st["visible32"], ratio, budget, packed)
        attn = torch.zeros(T, nh, hd, dtype=BF16, device=x.device)
        key_cache, value_cache = kv_view.transpose(1, 2).split(hd, dim=-1)
        VQ.qsa_sparse_paged_attention(q, key_cache, value_cache, packed, st["attn_table32"], st["tok2req32"], False,
                                      attn, output_gate=gate)
        part = linear(attn.view(T, nh * hd), W[f"L{i}.o_proj"])
        return self.tp.all_reduce_bf16_partials(part)

    def _qsa(self, i, x, st):
        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        if _QSA_IMPL == "vllm" and st.get("pos3") is not None and Q <= 1 + 3:
            return self._qsa_vllm(i, x, st)
        T = B * Q
        nh, hd = self.local_heads, cfg.head_dim
        ih, idim, ratio = cfg.idx_heads, cfg.idx_dim, cfg.idx_ratio
        proj = linear(x, W[f"L{i}.in_proj"])
        qg = proj[:, : nh * 2 * hd].view(T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        o = nh * 2 * hd
        k = proj[:, o : o + hd].view(T, 1, hd)
        v = proj[:, o + hd : o + 2 * hd].view(T, 1, hd)
        o += 2 * hd
        iq = proj[:, o : o + ih * idim].view(T, ih, idim)
        raw = proj[:, o + ih * idim : o + (ih + 1) * idim]
        pos = st["positions"]
        q = self.rope.apply(gemma_rms(q, W[f"L{i}.q_norm"], cfg.eps), pos)
        k = self.rope.apply(gemma_rms(k, W[f"L{i}.k_norm"], cfg.eps), pos)
        kv_view = st["views"][(i, "kv")]
        bs = kv_view.shape[2]
        blk, offs = st["kv_block"], st["kv_off"]
        kv_view[blk, 0, offs] = torch.cat([k[:, 0], v[:, 0]], -1)

        iq = self.rope.apply(gemma_rms(iq, W[f"L{i}.iq_norm"], cfg.eps), pos)
        ring = st["views"][(i, "raw")]
        rb = st["ring_block"]
        prev = ring[rb[:, None], st["prev_ring_slot"], 0, :idim]
        prev = prev * st["prev_valid"][..., None].to(prev.dtype)
        seqk = torch.cat([prev, raw.view(B, Q, idim)], 1)
        ring_rows = torch.cat([raw, st["pos_bf16"]], -1).view(B, Q, -1)
        w0 = st["ring_first_row"]
        ring[rb[:, None].expand(B, Q - w0), st["ring_slot"][:, w0:], 0] = ring_rows[:, w0:]
        pooled = seqk.unfold(1, ratio, 1).float().mean(-1).to(BF16)
        ck = self.rope.apply(gemma_rms(pooled.view(T, 1, idim), W[f"L{i}.ik_norm"], cfg.eps), st["group_start"])
        cmp = st["views"][(i, "cmp")]
        cb, co = st["cmp_block"], st["cmp_off"]
        old = cmp[cb, co, 0]
        closing = torch.gather(ck.view(B, Q, idim), 1, st["close_row"][..., None].expand(B, Q, idim))
        cmp[cb, co, 0] = torch.where(st["close_in_step"][..., None], closing, old)

        bt = st["attn_table"]
        Lmax = bt.shape[1] * bs
        kv = kv_view[bt, 0].reshape(B, Lmax, 2 * hd)
        keys = kv[..., :hd]
        vals = kv[..., hd:]
        q4 = q.view(B, Q, nh, hd).float()
        scores = torch.einsum("bqhd,bld->bqhl", q4, keys.float()) * (hd**-0.5)
        mask = st["attn_mask"]
        if st["need_select"]:
            per_blk = cmp.shape[1]
            ckeys = cmp[bt, :, 0].reshape(B, bt.shape[1] * per_blk, idim).float()
            s = torch.einsum("bqhd,bnd->bqhn", iq.view(B, Q, ih, idim).float(), ckeys).clamp_min(0).sum(2)
            nb = s.shape[-1]
            visible = st["visible_blocks"]
            col = torch.arange(nb, device=s.device)
            s = s.masked_fill(col[None, None, :] >= visible[..., None], float("-inf"))
            topk = cfg.idx_budget // ratio
            sel = torch.zeros_like(s, dtype=torch.bool)
            idx = s.topk(min(topk, nb), dim=-1).indices
            sel.scatter_(-1, idx, True)
            sel &= col[None, None, :] < visible[..., None]
            tok_sel = sel.repeat_interleave(ratio, dim=-1)[..., :Lmax]
            tail = torch.arange(Lmax, device=s.device)[None, None, :] >= (visible * ratio)[..., None]
            sparse = (tok_sel | tail) & mask
            use_sparse = (visible > topk)[..., None]
            mask = torch.where(use_sparse, sparse, mask)
        scores = scores.masked_fill(~mask[:, :, None, :], float("-inf"))
        p = torch.softmax(scores, -1)
        attn = torch.einsum("bqhl,bld->bqhd", p, vals.float()).to(BF16).view(T, nh, hd)
        attn = (attn.float() * torch.sigmoid(gate.float())).to(BF16)
        part = linear(attn.reshape(T, nh * hd), W[f"L{i}.o_proj"])
        return self.tp.all_reduce_bf16_partials(part)

    def _hc_down(self, key, xn, use_combine=True):
        cfg, W = self.cfg, self.W
        return VH.down_and_inject(xn, W[key + ".down"], None, cfg.hc_lowrank, cfg.hc, use_combine, linear)

    def _hc_mix(self, key, x):

        cfg, W = self.cfg, self.W
        xn = VH.grouped_gemma_rmsnorm(x, W[key + ".norm"], cfg.eps, cfg.hc)
        lowrank, inj = self._hc_down(key, xn)
        return x, VH.up_gate_mix(lowrank, xn, W[key + ".up"], cfg.hc, linear), inj

    def _hc_combine_and_mix(self, key, x, block, inj, use_combine=True):

        cfg, W = self.cfg, self.W
        x, xn = VH.hc_combine_norm(x, block, inj, W[key + ".norm"], cfg.eps, cfg.hc)
        lowrank, new_inj = self._hc_down(key, xn, use_combine)
        return x, VH.up_gate_mix(lowrank, xn, W[key + ".up"], cfg.hc, linear), new_inj

    def _moe_fi(self, i, x):

        cfg, W = self.cfg, self.W
        fi = self.__dict__.setdefault("_fi_moe", {})
        if i not in fi:
            fi[i] = VM.prepare_weights(W[f"L{i}.w13"], W[f"L{i}.w2"])
        g1, g2, ip = fi[i]
        logits = linear(x, W[f"L{i}.router"])
        return VM.routed_moe(x.contiguous(), logits, g1, g2, ip, cfg.experts, cfg.topk)

    def _moe(self, i, x):
        cfg, W = self.cfg, self.W
        T = x.shape[0]
        if _MOE_IMPL == "vllm" and cfg.norm_topk:
            y = self._moe_fi(i, x)
        else:
            logits = linear(x, W[f"L{i}.router"]).float()
            probs = torch.softmax(logits, -1)
            topv, topi = probs.topk(cfg.topk, dim=-1)
            if cfg.norm_topk:
                topv = topv / topv.sum(-1, keepdim=True)
            inter = W[f"L{i}.w2"].shape[-1]
            if T >= _MOE_SORT_MIN_T:
                y = self._moe_sorted(i, x, topi, topv, inter)
            else:
                y = self._moe_gather(i, x, topi, topv, inter)
        sh = linear(x, W[f"L{i}.sw13"])
        si = sh.shape[-1] // 2
        if _MOE_COMBINE == "vllm":

            g = sh[:, :si].float()
            sact = ((g / (1.0 + torch.exp(-g))).to(BF16).float() * sh[:, si:].float()).to(BF16)
            sout = linear(sact, W[f"L{i}.sw2"])
            shared = torch.sigmoid(linear(x, W[f"L{i}.sgate"])) * sout
            part = shared + y.to(BF16)
            return self.tp.all_reduce_bf16_partials(part)
        sg, su = sh[:, :si].float(), sh[:, si:].float()
        sact = (sg * torch.sigmoid(sg) * su).to(BF16)
        sout = linear(sact, W[f"L{i}.sw2"]).float()
        sgate = torch.sigmoid(linear(x, W[f"L{i}.sgate"]).float())
        part = (y + sgate * sout).to(BF16)
        return self.tp.all_reduce_bf16_partials(part)

    def _moe_sorted(self, i, x, topi, topv, inter):

        cfg, W = self.cfg, self.W
        T = x.shape[0]
        flat = topi.flatten()
        order = flat.argsort()
        counts = torch.bincount(flat, minlength=cfg.experts).tolist()
        out = torch.zeros(T * cfg.topk, x.shape[1], dtype=F32, device=x.device)
        wts = topv.flatten()
        start = 0
        for e, c in enumerate(counts):
            if not c:
                continue
            rows = order[start : start + c]
            start += c
            h13 = linear(x[rows // cfg.topk], W[f"L{i}.w13"][e])
            gt, up = h13[:, :inter].float(), h13[:, inter:].float()
            act = (gt * torch.sigmoid(gt) * up).to(BF16)
            y = linear(act, W[f"L{i}.w2"][e])
            out[rows] = (y.float() * wts[rows, None]).to(BF16).float()
        return out.view(T, cfg.topk, -1).sum(1)

    def _moe_gather(self, i, x, topi, topv, inter):
        cfg, W = self.cfg, self.W
        T = x.shape[0]
        w13 = W[f"L{i}.w13"][topi.flatten()]
        h13 = torch.bmm(w13, x.repeat_interleave(cfg.topk, 0)[:, :, None]).squeeze(-1)
        gt, up = h13[:, :inter].float(), h13[:, inter:].float()
        act = (gt * torch.sigmoid(gt) * up).to(BF16)
        w2 = W[f"L{i}.w2"][topi.flatten()]
        y = torch.bmm(w2, act[:, :, None]).squeeze(-1)
        return (y.float() * topv.flatten()[:, None]).to(BF16).view(T, cfg.topk, -1).float().sum(1)

    def _ple(self, i, hidden, st):
        cfg, W = self.cfg, self.W
        B, Q = st["B"], st["Q"]
        T = B * Q
        ids = st["ngram_ids"]
        local = ids - self.ple_start
        ok = (local >= 0) & (local < self.ple_rows)
        rows = W["ple.table"][local.clamp(0, max(self.ple_rows - 1, 0))]
        rows = rows * ok[..., None].to(rows.dtype)
        emb = self.tp.all_reduce_exact(rows.reshape(T, -1).contiguous())
        kv = linear(emb, W["ple.kv_proj"])
        H, hc = cfg.hidden, cfg.hc
        if _PLE_IMPL == "vllm" and st["has_initial"] is None and (Q == 1 or st["spec"]):

            gated, normed = VP.ple_gate(kv[:, : hc * H], kv[:, hc * H :], hidden.contiguous(), W["ple.norm_key"],
                                        W["ple.norm_query"], W["ple.norm_conv"], cfg.eps)
            conv_state = st["views"][(i, "ple")].transpose(-1, -2)
            slots = st["mamba_slot0"][GROUP_PLE].to(torch.int32)
            wconv = W["ple.conv_w"].to(hidden.dtype)
            if Q == 1 and not st["spec"]:
                VP.ple_conv(normed, gated, conv_state, wconv, slots, hidden, mode="decode", dilation=cfg.ngram)
            else:
                VP.ple_conv(normed, gated, conv_state, wconv, slots, hidden, mode="spec", dilation=cfg.ngram,
                            query_start_loc=st["qsl32"], num_accepted_tokens=st["nacc32"], spec_query_len=Q)
            return gated
        key = kv[:, : hc * H].view(T, hc, H)
        value = kv[:, hc * H :]
        kn = gemma_rms(key.reshape(T, hc * H), W["ple.norm_key"], cfg.eps, groups=hc).view(T, hc, H)
        qn = gemma_rms(hidden, W["ple.norm_query"], cfg.eps, groups=hc).view(T, hc, H)
        prod = (kn.float() * qn.float()).to(BF16)
        d = prod.float().sum(-1).to(BF16).float() / math.sqrt(H)
        d = d.to(BF16).float()
        sign = torch.sign(d)
        mag = torch.sqrt(torch.clamp(d.abs(), min=1e-6)).to(BF16).float()
        g = torch.sigmoid(sign * mag).to(BF16).float()
        gated = (g[..., None] * value.float()[:, None, :]).to(BF16)
        gf = gated.float()
        normed = (gf * torch.rsqrt(gf.square().mean(-1, keepdim=True) + cfg.eps) * (1.0 + W["ple.norm_conv"].float().view(hc, H))).to(BF16)
        C = hc * H
        state_view = st["views"][(i, "ple")]
        slot = st["mamba_slot0"][GROUP_PLE]
        sl = cfg.ple_state_len
        state = state_view[slot]
        idx = st["conv_off"][:, None] + torch.arange(sl, device=hidden.device)[None, :]
        prior = torch.gather(state, 1, idx[:, :, None].expand(B, sl, C))
        if st["has_initial"] is not None:
            prior = prior * st["has_initial"][:, None, None].to(prior.dtype)
        seq = torch.cat([prior, normed.view(B, Q, C)], 1)
        w = W["ple.conv_w"].float()
        dil = cfg.ngram
        acc = seq[:, 0:Q].float() * w[:, 0]
        for kk in range(1, cfg.ple_kernel):
            acc = acc + seq[:, dil * kk : dil * kk + Q].float() * w[:, kk]
        conv = acc.to(BF16).float()
        conv_out = (conv * torch.sigmoid(conv)).to(BF16).view(T, C)
        keep = st["ple_keep"]
        state_view[slot, :keep] = seq[:, seq.shape[1] - keep :]
        ple_out = (gated.view(T, C).float() + conv_out.float()).to(BF16)
        return (hidden.float() + ple_out.float()).to(BF16)

    def forward(self, st) -> torch.Tensor:
        cfg, W = self.cfg, self.W
        tokens = st["tokens"]
        if cfg.ple_layers:
            st["ngram_ids"] = ngram_ids(tokens, st["ngram_context"], st["Q"], W, cfg)
        x = W["embed"][tokens].repeat(1, cfg.hc)
        block_out, inj = None, None
        if _HC_IMPL == "vllm":

            for i in range(cfg.num_layers):
                if i in cfg.ple_layers:
                    if block_out is not None:
                        x = VH.hc_combine(x, block_out, inj, cfg.hc)
                        block_out = inj = None
                    x = self._ple(i, x, st)
                if block_out is not None:
                    x, h, inj = self._hc_combine_and_mix(f"L{i}.ahc", x, block_out, inj)
                else:
                    x, h, inj = self._hc_mix(f"L{i}.ahc", x)
                a = self._qsa(i, h, st) if cfg.is_attention(i) else self._gdn(i, h, st)
                x, h, inj = self._hc_combine_and_mix(f"L{i}.mhc", x, a, inj)
                block_out = self._moe(i, h)
            _, h, _ = self._hc_combine_and_mix("mixer", x, block_out, inj, use_combine=False)
            h = h[st["logits_indices"]]
            local = linear(h, W["lm_head"])
            return self.tp.all_gather_last(local).float()
        for i in range(cfg.num_layers):
            if i in cfg.ple_layers:
                if block_out is not None:
                    x = hc_combine(x, block_out, inj, cfg.hc)
                    block_out = inj = None
                x = self._ple(i, x, st)
            if block_out is not None:
                x = hc_combine(x, block_out, inj, cfg.hc)
            h, inj = hc_mix(x, W, f"L{i}.ahc", cfg)
            a = self._qsa(i, h, st) if cfg.is_attention(i) else self._gdn(i, h, st)
            x = hc_combine(x, a, inj, cfg.hc)
            h, inj = hc_mix(x, W, f"L{i}.mhc", cfg)
            block_out = self._moe(i, h)
        x = hc_combine(x, block_out, inj, cfg.hc)
        h, _ = hc_mix(x, W, "mixer", cfg, combine=False)
        h = h[st["logits_indices"]]
        local = linear(h, W["lm_head"])
        return self.tp.all_gather_last(local).float()

def ngram_ids(tokens: torch.Tensor, context: torch.Tensor, q_len: int, W: dict, cfg: FlashNextConfig) -> torch.Tensor:

    B = context.shape[0]
    ctx_len = cfg.ngram_ctx
    tok = tokens.view(B, q_len).long()
    hist = torch.cat([context.long(), tok], 1)
    mult = W["ple.multipliers"]
    heads = ctx_len * cfg.heads_per_ngram
    order = torch.arange(heads, device=tokens.device) // cfg.heads_per_ngram + 2
    mixed = (tok * mult[0])[..., None].expand(B, q_len, heads)
    crossed = torch.zeros(B, q_len, dtype=torch.bool, device=tokens.device)
    for shift in range(1, ctx_len + 1):
        cand = hist[:, ctx_len - shift : ctx_len - shift + q_len]
        cand = torch.where(crossed, torch.full_like(cand, cfg.eos), cand)
        crossed = crossed | (cand == cfg.eos)
        term = (cand * mult[shift])[..., None]
        mixed = mixed ^ torch.where(order > shift, term, torch.zeros_like(term))
    sizes = W["ple.head_sizes"]
    rem = torch.remainder(mixed, sizes)
    return (rem + W["ple.head_offsets"]).view(B * q_len, heads)

def first_attention_layer(cfg: FlashNextConfig) -> int:
    return next(i for i in range(cfg.num_layers) if cfg.is_attention(i))

def block_tables_of(prepared: dict) -> list:
    if "block_tables" in prepared:
        return list(prepared["block_tables"])
    return [prepared[f"block_table_{g}"] for g in range(6)]

def derive_inputs(cfg: FlashNextConfig, prepared: dict, views: dict, mode: str, B: int, Q: int, has_initial=None) -> dict:

    dev = prepared["tokens"].device
    tokens = prepared["tokens"].long()
    pos = prepared["positions"]
    if pos.dim() == 2:
        pos = pos[0]
    pos = pos.long()
    bts = [bt.long() for bt in block_tables_of(prepared)]
    spec = mode in ("verify", "mtp") and Q > 1
    nacc = prepared.get("prior_num_accepted")
    nacc = torch.ones(B, dtype=torch.long, device=dev) if nacc is None else nacc.long()
    st = {"B": B, "Q": Q, "tokens": tokens, "positions": pos, "views": views, "has_initial": has_initial}
    st["mamba_slot0"] = [bt[:, 0] for bt in bts[:4]]
    st["spec"] = spec
    st["nacc32"] = nacc.to(torch.int32)
    st["qsl32"] = torch.arange(0, (B + 1) * Q, Q, dtype=torch.int32, device=dev)
    if spec:
        off = (nacc - 1).clamp(0, Q - 1)
        st["conv_off"] = off
        st["ssm_read"] = [bt.gather(1, off.clamp_max(bt.shape[1] - 1)[:, None]).squeeze(1) for bt in bts[:3]]
        st["ssm_write"] = [bt[:, :Q] for bt in bts[:3]]
        st["ssm_idx32"] = [bt[:, :Q].to(torch.int32).contiguous() for bt in bts[:3]]
        st["ssm_write_all"] = True
        st["conv_keep"] = cfg.conv_kernel - 1 + Q - 1
        st["ple_keep"] = cfg.ple_state_len + Q - 1
    else:
        st["conv_off"] = torch.zeros(B, dtype=torch.long, device=dev)
        st["ssm_read"] = [bt[:, 0] for bt in bts[:3]]
        st["ssm_write"] = [bt[:, :1] for bt in bts[:3]]
        st["ssm_write_all"] = False
        st["conv_keep"] = cfg.conv_kernel - 1
        st["ple_keep"] = cfg.ple_state_len
    a0 = first_attention_layer(cfg)
    ratio = cfg.idx_ratio
    p2 = pos.view(B, Q)
    bs = views[(a0, "kv")].shape[2]
    bt5 = bts[GROUP_ATTN]
    st["kv_block"] = bt5.gather(1, p2 // bs).flatten()
    st["kv_off"] = (p2 % bs).flatten()
    cap = views[(a0, "raw")].shape[1]
    st["ring_block"] = bts[GROUP_RAW][:, 0]
    st["ring_slot"] = p2 % cap
    st["ring_first_row"] = max(0, Q - cap)
    prevpos = p2[:, :1] - (ratio - 1) + torch.arange(ratio - 1, device=dev)[None, :]
    st["prev_ring_slot"] = prevpos.remainder(cap)
    st["prev_valid"] = prevpos >= 0
    st["pos_bf16"] = torch.stack([pos, pos, pos], -1).contiguous().view(BF16)
    st["group_start"] = (pos - (ratio - 1)).clamp_min(0)
    per_block = views[(a0, "cmp")].shape[1]
    group = p2 // ratio
    st["cmp_block"] = bt5.gather(1, (group // per_block).clamp_max(bt5.shape[1] - 1))
    st["cmp_off"] = group % per_block
    close = torch.arange(Q, device=dev)[None, :] + (ratio - 1 - p2 % ratio)
    st["close_in_step"] = close < Q
    st["close_row"] = close.clamp_max(Q - 1)
    lmax = bt5.shape[1] * bs
    st["attn_table"] = bt5
    st["attn_mask"] = torch.arange(lmax, device=dev)[None, None, :] <= p2[..., None]
    st["visible_blocks"] = (p2 + 1) // ratio

    T = B * Q
    req = torch.arange(B, device=dev).repeat_interleave(Q)
    raw_pos = prepared["positions"]
    st["pos3"] = (raw_pos if raw_pos.dim() == 2 else pos[None, :].expand(3, T)).long()
    st["tok2req32"] = req.to(torch.int32)
    st["logical_pos"] = pos
    seq_len = p2[:, -1] + 1
    st["visible32"] = torch.minimum((pos + 1) // ratio, seq_len[req] // ratio).clamp_min(0).to(torch.int32)
    rawt = bts[GROUP_RAW]
    st["raw_table32"] = rawt.to(torch.int32)
    rblk = rawt[req, 0]
    rows = torch.arange(T, device=dev)
    keep = (rblk > 0) & (pos >= 0) & (rows + cap >= ((req + 1) * Q))
    st["raw_slots"] = torch.where(keep, rblk * cap + pos.remainder(cap), torch.full_like(pos, -1))
    cpos = pos // ratio
    cslot = bt5[req, (cpos // per_block).clamp_max(bt5.shape[1] - 1)] * per_block + cpos % per_block
    st["cmp_slots"] = torch.where((pos + 1).remainder(ratio) == 0, cslot, torch.full_like(pos, -1))
    nwork = seq_len // ratio - (seq_len - Q) // ratio
    nwork = nwork.clamp_min(1)
    kstart = torch.cat([nwork.new_zeros(1), nwork.cumsum(0)])
    work = torch.arange(int(B * (Q // ratio + 2)), device=dev)
    wreq = torch.searchsorted(kstart[1:], work, right=True)
    active = work < kstart[-1]
    st["k_work"] = torch.stack([torch.where(active, wreq, -1), torch.where(active, work - kstart[wreq.clamp_max(B - 1)], -1)],
                               1).to(torch.int32).contiguous()
    st["kv_slots"] = st["kv_block"] * bs + st["kv_off"]
    st["attn_table32"] = bt5.to(torch.int32)
    st["need_select"] = (lmax // ratio) > (cfg.idx_budget // ratio)
    li = prepared.get("logits_indices")
    st["logits_indices"] = torch.arange(B * Q, device=dev) if li is None else li.long()
    st["ngram_context"] = prepared["ngram_context"].long()
    return st

def ngram_context_from_prefix(cfg: FlashNextConfig, prefix_token_ids, device) -> torch.Tensor:

    rows = []
    for ids in prefix_token_ids:
        ids = torch.as_tensor(ids).flatten().tolist()
        ctx = [cfg.eos] * cfg.ngram_ctx + [int(t) for t in ids]
        rows.append(ctx[-cfg.ngram_ctx :])
    return torch.tensor(rows, dtype=torch.int32, device=device)

class FlashNextStep:

    def __init__(self, model: FlashNextRank, prepared: dict, cache: dict, mode: str, has_initial=None):
        cfg = model.cfg
        self.model = model
        dev = model.device
        self.views = resolve_views(cfg, cache)
        self.prepared = {}
        for k, v in prepared.items():
            if torch.is_tensor(v):
                self.prepared[k] = v if v.device == dev else v.to(dev)
            elif k == "block_tables":
                self.prepared[k] = [t if t.device == dev else t.to(dev) for t in v]
            else:
                self.prepared[k] = v
        qsl = self.prepared["query_start_loc"].cpu().long()
        lens = (qsl[1:] - qsl[:-1]).tolist()
        if not lens or any(n != lens[0] for n in lens):
            raise ValueError("FlashNextStep expects a uniform query length per request")
        self.B, self.Q = len(lens), int(lens[0])
        if "ngram_context" not in self.prepared:
            self.prepared["ngram_context"] = ngram_context_from_prefix(cfg, self.prepared["prefix_token_ids"], dev)
        self.mode = mode
        self.has_initial = has_initial

    @torch.inference_mode()
    def __call__(self) -> torch.Tensor:
        st = derive_inputs(self.model.cfg, self.prepared, self.views, self.mode, self.B, self.Q, self.has_initial)
        return self.model.forward(st)
