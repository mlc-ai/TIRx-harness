# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""The checker performance standard: MK's cost at real scale, on the 8 frontiers that timed out under the compiled
checker before the interpreter. They are pressure frontiers, whose limit is max(300 s, 5 times the NumSim
floor). Compare two checker builds on them with ``python -m examples.perf_standard_run``."""

FRONTIERS = (
    ("cudnn_sm100_bsa_forward_combine_blk64", "pressure_h8_sq2048_s8"),
    ("flashinfer_mamba_ssu_mtp_simple", "pressure_b64_h64_d64_s128_t4"),
    ("msa_sparse_atten_fwd_combine", "pressure_ring_tenth_qh16_t16"),
    ("flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin", "pressure_bench_g4_m512_n4096_k7168"),
    ("flashinfer_blockscaled_contiguous_gather_grouped_gemm_swiglu_fusion_rubin", "pressure_bench_g4_m1024_n4096_k7168"),
    ("flashinfer_gdn_decode_bf16_wide_vec_mtp", "pressure_t8_b512_h2_hv4_tv128"),
    ("flashinfer_gdn_decode_fp32_mtp_warp", "pressure_t8_b128_h2_hv8_tv32_ilp4_sv0"),
    ("mega_moe", "rank1-sm148-t4096-e384"),
)
