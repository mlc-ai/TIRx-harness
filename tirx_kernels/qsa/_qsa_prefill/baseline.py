# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright TIRx authors

"""Rubin QSA incumbent with FP32 pooling and FP32 split numerators, scored against the independent oracle."""

def prepare(*args):
    from . import incumbent
    from .benchmark import tirx_prepare

    return tirx_prepare(incumbent, *args)


def run(call, data):
    call()
    return data["output"], data["new_keys"]
