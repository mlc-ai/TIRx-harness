# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Flash-Next vllm moe."""


import torch

_FI = None

def flashinfer073():

    global _FI
    if _FI is None:
        import flashinfer

        if not flashinfer.__version__.startswith("0.7.3"):
            raise RuntimeError(f"vllm_moe needs FlashInfer 0.7.3 (the oracle's); got {flashinfer.__version__} "
                               f"from {flashinfer.__file__}.")
        _FI = flashinfer
    return _FI

def round_up(x: int, m: int) -> int:
    return (x + m - 1) // m * m

def prepare_weights(w13: torch.Tensor, w2: torch.Tensor, min_alignment: int = 128):

    fi = flashinfer073()
    from flashinfer.fused_moe.core import _maybe_get_cached_w3_w1_permute_indices, get_w2_permute_indices_with_cache

    E, H, inter = w2.shape
    ip = round_up(inter, min_alignment)
    if ip != inter:
        p13 = w13.new_zeros((E, 2 * ip, H))
        p13[:, :inter] = w13[:, :inter]
        p13[:, ip: ip + inter] = w13[:, inter:]
        p2 = w2.new_zeros((E, H, ip))
        p2[:, :, :inter] = w2
        w13, w2 = p13, p2
    else:
        w13, w2 = w13.contiguous().clone(), w2.contiguous().clone()
    del fi
    epilogue_tile_m, block_k = 128, 128
    cache = {}

    def convert(weight, is_w13):
        rows, cols = weight[0].view(torch.uint8).shape
        shape = (E, cols // block_k, rows, block_k)
        scratch = torch.empty(shape[1:], dtype=torch.uint8, device=weight.device)
        for i in range(E):
            eu8 = weight[i].view(torch.uint8)
            if is_w13:
                perm = _maybe_get_cached_w3_w1_permute_indices(cache, eu8, epilogue_tile_m, is_gated_act_gemm=True)
                perm = (perm + eu8.shape[0] // 2) % eu8.shape[0]
            else:
                perm = get_w2_permute_indices_with_cache(cache, eu8, epilogue_tile_m)
            blocks = eu8.view(eu8.shape[0], scratch.shape[0], block_k).permute(1, 0, 2)
            torch.index_select(blocks, 1, perm.to(eu8.device), out=scratch)
            eu8.view(-1).copy_(scratch.view(-1))

        e, r, c = weight.shape
        bk = 128 // weight.element_size()
        return weight.view(e, c // bk, r, bk)

    return convert(w13, True), convert(w2, False), ip

def routed_moe(x, router_logits, g1, g2, ip, num_experts, top_k, tactic=None):

    fi = flashinfer073()
    from flashinfer.fused_moe.core import ActivationType

    kw = dict(routing_logits=router_logits, routing_bias=None, hidden_states=x, gemm1_weights=g1, gemm2_weights=g2,
              num_experts=num_experts, top_k=top_k, n_group=None, topk_group=None, intermediate_size=ip,
              local_expert_offset=0, local_num_experts=num_experts, routed_scaling_factor=None,
              routing_method_type=4, activation_type=ActivationType.Swiglu.value, tune_max_num_tokens=8192,
              do_finalize=True)
    if tactic is None:
        return fi.fused_moe.trtllm_bf16_moe(**kw)
    from flashinfer.autotuner import AutoTuner

    orig = AutoTuner.choose_one

    def forced(self, name, runners, cfg, inputs, **k):
        return runners[0], tactic

    AutoTuner.choose_one = forced
    try:
        return fi.fused_moe.trtllm_bf16_moe(**kw)
    finally:
        AutoTuner.choose_one = orig

def valid_tactics(x, router_logits, g1, g2, ip, num_experts, top_k):

    fi = flashinfer073()
    from flashinfer.autotuner import AutoTuner

    got = {}
    orig = AutoTuner.choose_one

    def spy(self, name, runners, cfg, inputs, **k):
        got["tactics"] = runners[0].get_valid_tactics(inputs, None)
        return runners[0], -1

    AutoTuner.choose_one = spy
    try:
        from flashinfer.fused_moe.core import ActivationType

        fi.fused_moe.trtllm_bf16_moe(
            routing_logits=router_logits, routing_bias=None, hidden_states=x, gemm1_weights=g1, gemm2_weights=g2,
            num_experts=num_experts, top_k=top_k, n_group=None, topk_group=None, intermediate_size=ip,
            local_expert_offset=0, local_num_experts=num_experts, routed_scaling_factor=None, routing_method_type=4,
            activation_type=ActivationType.Swiglu.value, tune_max_num_tokens=8192, do_finalize=True)
    finally:
        AutoTuner.choose_one = orig
    return got.get("tactics")
