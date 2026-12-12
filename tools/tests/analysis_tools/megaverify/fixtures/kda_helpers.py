"""From the legacy kda_backward_packed port."""

import tirx_kernels.tirx_lite as txl
from tirx_harness.megaverify.permission import W


def _gate_offset(g_last, range_safe):
    return txl.Select(
        range_safe & (g_last < txl.float32(-80.0)) & (g_last >= txl.float32(-160.0)),
        txl.float32(80.0),
        txl.float32(0.0),
    )


def _gate_floor(range_safe):
    return txl.Select(range_safe, txl.float32(8.271806125530277e-25), txl.float32(0.0625))


def _needs_stable(g_last, range_safe):
    value = txl.local_scalar("float32")
    word = txl.local_scalar("uint32")
    txl.ptx.ex2.approx.ftz.f32(value, g_last + _gate_offset(g_last, range_safe))
    txl.ptx.cvt.rn.bf16x2.f32(word, value, value)
    return txl.reinterpret(
        (word & txl.uint32(0xFFFF)) << txl.uint32(16), ty="float32"
    ) < _gate_floor(range_safe)


def _mk_needs_stable(g_last, range_safe):
    shifted = g_last + txl.Select(
        range_safe & (g_last >= txl.float32(-160)) & (g_last < txl.float32(-80)),
        txl.float32(80),
        txl.float32(0),
    )
    decay = txl.call_pure_extern("ex2.approx.ftz.f32", shifted, ty="float32")
    rounded = txl.cast(txl.cast(decay, "bfloat16"), "float32")
    return rounded < txl.Select(range_safe, txl.float32(2.0**-80), txl.float32(0.0625))


def _mk_channel_fragments(tiles, stage_lo, stage_hi, channel, *, enabled=True, access=W):
    view = txl.decl_tensor(
        (tiles.buf.shape[0], 8, 8, 64),
        "bfloat16",
        data=tiles.buf.data,
        scope="shared",
    )
    quad, lane = channel // 32, channel % 32
    width = 2 if enabled is True else txl.Select(enabled, 2, 0)
    fragments = []
    for parity in (0, 1):
        row = 4 * parity + quad
        col = (2 * lane) ^ ((row & 7) << 3)
        fragments.append(access(view[stage_lo:stage_hi, :, row : row + 1, col : col + width]))
    return tuple(fragments)
