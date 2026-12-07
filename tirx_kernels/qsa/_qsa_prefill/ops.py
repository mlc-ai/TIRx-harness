# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""QSA prefill characterization, starting at the indexer's hidden-state input.

Main attention receives projected/rotated Q/K and V. Cached prefix index keys
are raw projections. The current chunk projects new index Q/K on every call.
"""

import math

import torch
import torch.nn.functional as F


def norm_rope(x, weight, cos, sin):
    xf = x.float()
    normalized = (
        xf * (xf.square().mean(-1, keepdim=True) + 1e-6).rsqrt() * (1 + weight.float())
    ).to(x.dtype)
    rot, rest = normalized.split([cos.size(-1), normalized.size(-1) - cos.size(-1)], -1)
    a, b = rot.chunk(2, -1)
    return torch.cat([rot * cos + torch.cat([-b, a], -1) * sin, rest], -1)


def pool_groups(raw):
    groups = raw[:len(raw) // 4 * 4].reshape(-1, 4, 128).float()
    a, b, c, d = groups.unbind(1)
    return ((((a + b) + c) + d) * 0.25).to(raw.dtype)


def reference(hidden, projection, prefix, qw, kw, cos, sin, q, k, v, budget=2048):
    # Row-wise CPU-style definition; run on the GPU with bounded oracle scratch.
    # Match BF16 projection rounding, independently evaluate selection/attention below.
    index = F.linear(hidden, projection)
    raw = torch.cat([prefix, index[:, -128:]])
    outputs = []
    for r in range(len(q)):
        stop = len(prefix) + r + 1
        count = stop // 4
        iq = norm_rope(index[r, :-128].reshape(4, 128), qw, cos[stop - 1], sin[stop - 1])
        pool = pool_groups(raw[: count * 4])
        ik = norm_rope(pool, kw, cos[: count * 4 : 4], sin[: count * 4 : 4])
        score = (ik.double() @ iq.double().T).clamp_min(0).sum(1)
        chosen = score.argsort(descending=True, stable=True)[: budget // 4]
        ids = torch.cat(
            [
                (chosen[:, None] * 4 + torch.arange(4, device=q.device)).flatten(),
                torch.arange(4 * count, stop, device=q.device),
            ]
        )
        keys, vals = [x[ids].transpose(0, 1).double() for x in (k, v)]
        query = q[r].reshape(keys.size(0), -1, q.size(-1)).double()
        outputs.append(
            (
                ((query @ keys.transpose(-1, -2)) / math.sqrt(q.size(-1))).softmax(-1) @ vals
            ).reshape_as(q[r])
        )
    return torch.stack(outputs), raw[len(prefix) :]
