"""参考激活曲线：SiLU 与 ELU，提供取值、导数与全局导数幅值上界。"""
from __future__ import annotations

import numpy


def _sigmoid(x):
    x = numpy.clip(x, -500.0, 500.0)
    return 1.0 / (1.0 + numpy.exp(-x))


def _silu(x):
    return x * _sigmoid(x)


def _dsilu(x):
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


def _elu(x):
    return numpy.where(x >= 0.0, x, numpy.exp(numpy.clip(x, -500.0, None)) - 1.0)


def _delu(x):
    return numpy.where(x >= 0.0, 1.0, numpy.exp(numpy.clip(x, -500.0, None)))


class Reference:
    """一条参考激活曲线。max_abs_deriv 为全域 |f'| 的安全上界，用于认证余量。"""

    def __init__(self, name: str):
        if name == "silu":
            self.name = "silu"
            self.value = _silu
            self.derivative = _dsilu
            self.max_abs_deriv = 1.2
        elif name == "elu":
            self.name = "elu"
            self.value = _elu
            self.derivative = _delu
            self.max_abs_deriv = 1.0
        else:
            raise ValueError(f"未知参考激活 {name!r}，可选 silu / elu")

    def __repr__(self):
        return f"Reference({self.name})"
