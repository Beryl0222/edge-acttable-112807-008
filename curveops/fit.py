"""曲线制备：整数系数分段线性逼近的拟合、认证与可行域收缩。

制品曲线由非空线段组成，第 i 段在 [x_i, x_{i+1}) 上取
    y(x) = y0_i + m_i * (x - x_i)
其中 x_i = x_code_i * input_step，y0_i = y0_code_i * output_step，
m_i = m_code_i * slope_step，三类系数都是整数（板卡只认整数系数）。
末段右端延伸到域右端。断点处曲线可以发生跳变，认证误差对每段取
闭区间上的 sup，天然覆盖两侧极限。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

import numpy

from .reference import Reference


class DomainNotRepresentable(ValueError):
    """申报域端点不在输入网格上。"""

    def __init__(self, domain, steps):
        self.domain = tuple(domain)
        lo = Fraction(str(domain[0])) / steps.input
        hi = Fraction(str(domain[1])) / steps.input
        super().__init__(
            "域端点不在输入网格上: %s；最近的网格端点为 [%s, %s]"
            % (self.domain, float(lo.numerator // lo.denominator * steps.input),
               float(-(-hi.numerator // hi.denominator) * steps.input))
        )


class Steps:
    """decode_steps：输入、输出、斜率三个量纲的整数物理步宽（精确有理数）。"""

    def __init__(self, input_step, output_step, slope_step):
        self.input = Fraction(str(input_step))
        self.output = Fraction(str(output_step))
        self.slope = Fraction(str(slope_step))
        if min(self.input, self.output, self.slope) <= 0:
            raise ValueError("decode_steps 必须为正")

    @property
    def interp_scale(self) -> Fraction:
        """板端整数插值比例：y_code 增量 = m_code*(c-c0) * scale。"""
        return self.input * self.slope / self.output

    def code_of(self, x) -> int:
        """物理输入到整数码，要求恰好落在网格上。"""
        q = Fraction(str(x)) / self.input
        if q.denominator != 1:
            raise DomainNotRepresentable((x, x), self)
        return q.numerator

    def as_strings(self):
        return [str(float(v)) for v in (self.input, self.output, self.slope)]

    def key(self):
        return (str(self.input), str(self.output), str(self.slope))

    def __repr__(self):
        return f"Steps(input={self.input}, output={self.output}, slope={self.slope})"


@dataclass
class Segment:
    """一条非空线段（整数系数）。"""

    x0_code: int
    y0_code: int
    m_code: int

    def as_list(self):
        return [self.x0_code, self.y0_code, self.m_code]


@dataclass
class FitResult:
    """一次拟合的结果：线段、认证误差上界与瓶颈位置。"""

    segments: list
    domain_codes: tuple
    cert_error: float
    bottleneck: dict = field(default_factory=dict)

    @property
    def used_segments(self) -> int:
        return len(self.segments)


def _scan_count(length: float, per_unit: int) -> int:
    return max(129, int(length * per_unit) + 1)


def _segment_cost(ref: Reference, steps: Steps, a: float, b: float):
    """段 [a,b] 上最优整数 (y0_code, m_code) 的扫描误差与参数。

    连续最优线（割线斜率 + 等振荡截距）附近枚举量化候选。
    """
    n = _scan_count(b - a, 64)
    g = numpy.linspace(a, b, n)
    f = ref.value(g)
    m_secant = (f[-1] - f[0]) / (b - a)
    slope_step = float(steps.slope)
    out_step = float(steps.output)
    m0 = m_secant / slope_step
    best = None
    for dm in range(-6, 7):
        m_code = int(round(m0)) + dm
        m = m_code * slope_step
        gap = f - m * g
        t_star = (gap.max() + gap.min()) / 2.0
        y0_star = m * a + t_star
        y0_base = int(round(y0_star / out_step))
        for dy in (-1, 0, 1):
            y0_code = y0_base + dy
            err = numpy.abs(y0_code * out_step + m * (g - a) - f).max()
            if best is None or err < best[0]:
                best = (err, y0_code, m_code)
    return best  # (scan_err, y0_code, m_code)


class CostMatrix:
    """同一 (参考曲线, 申报域, decode_steps) 下的段代价矩阵，供多次拟合复用。"""

    def __init__(self, ref: Reference, domain, steps: Steps):
        self.ref = ref
        self.steps = steps
        self.c0 = steps.code_of(domain[0])
        self.c1 = steps.code_of(domain[1])
        if self.c1 <= self.c0:
            raise ValueError(f"域为空或端点次序错误: {domain}")
        in_step = float(steps.input)
        self.xs = numpy.arange(self.c0, self.c1 + 1, dtype=numpy.float64) * in_step
        n = len(self.xs)
        self.cost = numpy.full((n, n), numpy.inf)
        self.pick = numpy.zeros((n, n, 2), dtype=numpy.int64)
        for i in range(n - 1):
            for j in range(i + 1, n):
                err, y0_code, m_code = _segment_cost(ref, steps, self.xs[i], self.xs[j])
                self.cost[i, j] = err
                self.pick[i, j] = (y0_code, m_code)

    def fit(self, c_lo: int, c_hi: int, segment_limit: int) -> FitResult:
        """在码区间 [c_lo, c_hi] 上用不超过 segment_limit 条非空段做 minimax 拟合。"""
        i0 = c_lo - self.c0
        i1 = c_hi - self.c0
        if not (0 <= i0 < i1 < len(self.xs)):
            raise ValueError(f"码区间 [{c_lo}, {c_hi}] 超出申报域")
        n = i1 + 1
        inf = float("inf")
        dp = numpy.full((n, segment_limit + 1), inf)
        par = numpy.full((n, segment_limit + 1), -1, dtype=numpy.int64)
        dp[i0, 0] = -1.0
        for j in range(i0 + 1, n):
            for s in range(1, segment_limit + 1):
                col = dp[i0:j, s - 1]
                ok = numpy.isfinite(col)
                if not ok.any():
                    continue
                cand = numpy.maximum(col, self.cost[i0:j, j])
                cand[~ok] = inf
                k = int(numpy.argmin(cand))
                dp[j, s] = cand[k]
                par[j, s] = i0 + k
        used = min(range(1, segment_limit + 1), key=lambda s: (dp[i1, s], s))
        if not numpy.isfinite(dp[i1, used]):
            raise ValueError("拟合失败：段预算不足以覆盖域")
        segments = []
        j, s = i1, used
        while j > i0:
            i = int(par[j, s])
            y0_code, m_code = (int(v) for v in self.pick[i, j])
            segments.append(Segment(self.c0 + i, y0_code, m_code))
            j, s = i, s - 1
        segments.reverse()
        result = FitResult(segments, (c_lo, c_hi), float(dp[i1, used]))
        result.cert_error, result.bottleneck = certify(
            self.ref, self.steps, segments, (self.xs[i0], self.xs[i1]))
        return result


def certify(ref: Reference, steps: Steps, segments, domain) -> tuple:
    """认证全域 sup |pwl - ref| 的上界，返回 (上界, 瓶颈信息)。

    每段在闭区间上密集扫描（每物理单位 16384 点），再加 Lipschitz 余量
    (|m| + max|ref'|) * h/2，因此上界对整个申报域严格成立，而非只查校准点。
    """
    out_step = float(steps.output)
    slope_step = float(steps.slope)
    worst = 0.0
    bottleneck = {}
    hi = float(domain[1])
    for idx, seg in enumerate(segments):
        a = seg.x0_code * float(steps.input)
        b = segments[idx + 1].x0_code * float(steps.input) if idx + 1 < len(segments) else hi
        m = seg.m_code * slope_step
        y0 = seg.y0_code * out_step
        n = _scan_count(b - a, 16384)
        g = numpy.linspace(a, b, n)
        err = numpy.abs(y0 + m * (g - a) - ref.value(g))
        lip = abs(m) + ref.max_abs_deriv
        bound = float(err.max()) + lip * float(g[1] - g[0]) / 2.0
        if bound > worst:
            k = int(numpy.argmax(err))
            worst = bound
            bottleneck = {
                "segment_index": idx,
                "x": float(g[k]),
                "scan_error": float(err[k]),
                "lipschitz_margin": bound - float(err[k]),
            }
    return worst, bottleneck


def shrink_to_feasible(matrix: CostMatrix, segment_limit: int, max_error: float):
    """申报域达不到申明误差时，贪心收缩出仍可行的最大服务区间。

    每次把认证瓶颈所在的一端向内退一个输入网格，直到满足误差或域为空。
    返回 (FitResult, 收缩轨迹)；无可行子域时 FitResult 为 None。
    """
    c_lo, c_hi = matrix.c0, matrix.c1
    trace = []
    while c_hi > c_lo:
        result = matrix.fit(c_lo, c_hi, segment_limit)
        trace.append({
            "domain": [float(matrix.xs[c_lo - matrix.c0]), float(matrix.xs[c_hi - matrix.c0])],
            "cert_error": result.cert_error,
        })
        if result.cert_error <= max_error:
            return result, trace
        x_bad = result.bottleneck.get("x", 0.5 * (matrix.xs[c_lo - matrix.c0] + matrix.xs[c_hi - matrix.c0]))
        mid = 0.5 * (matrix.xs[c_lo - matrix.c0] + matrix.xs[c_hi - matrix.c0])
        if x_bad <= mid:
            c_lo += 1
        else:
            c_hi -= 1
    return None, trace
