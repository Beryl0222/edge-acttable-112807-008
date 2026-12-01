"""算子执行与接入判断：板端整数执行、误差带判别、准入判断、训练敏感性。

约定（与 README 一致）：
- 判别分数 = 量化激活 + 有符号残差；报警阈值为分数阈值，等于时触发报警侧。
- 误差带 = 认证曲线误差 + 输出步宽一半（板端输出取整）。带跨过阈值即
  不确定，送人工复核，不允许以近似中心值触发自动分拣。
- 误差保证覆盖整个申报有效域（认证见 fit.certify），而非只查校准点。
- 未定比的分母 = 当前设备校准集中落在申报域内的 输入×阈值 对数。
- 断点处按从右侧求导，域右端取左侧；饱和区数值按板卡钳位、梯度按
  训练协议置 0；近似曲线负责自身梯度，跨门限的样本给出训练不可用标志，
  板端硬判不被当作可微概率。
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction

from .artifact import artifact_id, artifact_segments, artifact_steps, build_artifact
from .fit import certify, shrink_to_feasible
from .reference import Reference

JUDGMENT_FORMAT = "curveops.judgment/1"


def round_half_even(q: Fraction) -> int:
    """有理数最近偶取整（板端输出取整与输入吸附共用）。"""
    floor = q.numerator // q.denominator
    rem = q - floor
    if rem < Fraction(1, 2):
        return floor
    if rem > Fraction(1, 2):
        return floor + 1
    return floor if floor % 2 == 0 else floor + 1


def _segment_index(segments, code=None, x=None, steps=None) -> int:
    """右连续段查找：断点属于其右侧段；域右端属于末段（左侧约定）。"""
    if code is not None:
        key = code
        starts = [seg.x0_code for seg in segments]
    else:
        key = x
        starts = [seg.x0_code * float(steps.input) for seg in segments]
    idx = 0
    for i, start in enumerate(starts):
        if start <= key:
            idx = i
        else:
            break
    return idx


def evaluate_code(artifact: dict, code: int):
    """板端整数执行：输入码 -> (输出码, 是否饱和)。全程整数/有理数运算。"""
    steps = artifact_steps(artifact)
    segments = artifact_segments(artifact)
    c0, c1 = artifact["domain_codes"]
    saturated = False
    c = int(code)
    if c < c0:
        c, saturated = c0, True
    elif c > c1:
        c, saturated = c1, True
    seg = segments[_segment_index(segments, code=c)]
    delta = Fraction(seg.m_code * (c - seg.x0_code)) * steps.interp_scale
    return seg.y0_code + round_half_even(delta), saturated


def curve_value(artifact: dict, x: float) -> float:
    """制品曲线在物理 x 处的取值（训练侧；饱和区按板卡钳位）。"""
    steps = artifact_steps(artifact)
    segments = artifact_segments(artifact)
    lo, hi = artifact["input_domain"]
    x = min(max(x, lo), hi)
    seg = segments[_segment_index(segments, x=x, steps=steps)]
    return float(steps.output * seg.y0_code) + float(steps.slope * seg.m_code) * (
        x - seg.x0_code * float(steps.input))


def curve_derivative(artifact: dict, x: float):
    """制品曲线在物理 x 处的导数与结点身份；饱和区按训练协议给 0。

    返回 (导数, 是否饱和, 结点身份)。断点从右侧求导，域右端取左侧。
    """
    steps = artifact_steps(artifact)
    segments = artifact_segments(artifact)
    lo, hi = artifact["input_domain"]
    if x < lo or x > hi:
        return 0.0, True, None
    idx = _segment_index(segments, x=x, steps=steps)
    seg = segments[idx]
    node = {
        "segment_index": idx,
        "x_code": seg.x0_code,
        "y0_code": seg.y0_code,
        "m_code": seg.m_code,
    }
    return float(steps.slope * seg.m_code), False, node


def _calibration_pairs(artifact: dict, calibration: dict):
    """校准样本按输入网格吸附后落在申报域内的 (码, 残差) 及域外计数。"""
    steps = artifact_steps(artifact)
    lo, hi = artifact["input_domain"]
    c0, c1 = artifact["domain_codes"]
    inside, outside = [], 0
    for x, r in zip(calibration["inputs"], calibration["residuals"]):
        if x < lo or x > hi:
            outside += 1
            continue
        code = round_half_even(Fraction(str(x)) / steps.input)
        if code < c0 or code > c1:
            outside += 1
            continue
        inside.append((code, float(r)))
    return inside, outside


def _straddle(score: float, band: float, threshold: float) -> bool:
    """误差带是否跨过阈值（等于阈值即触发报警侧，故 t<=上界 也算跨）。"""
    return score - band < threshold <= score + band


def _undecided_report(artifact: dict, band: float, thresholds, calibration: dict):
    steps = artifact_steps(artifact)
    inside, outside = _calibration_pairs(artifact, calibration)
    hits = []
    for code, r in inside:
        y_code, _ = evaluate_code(artifact, code)
        score = y_code * float(steps.output) + r
        for t in thresholds:
            if _straddle(score, band, t):
                hits.append({"code": code, "threshold": t, "score": score})
    total = len(inside) * len(thresholds)
    rate = (len(hits) / total) if total else 0.0
    return {
        "rate": rate,
        "undecided_pairs": len(hits),
        "total_pairs": total,
        "calibration_in_domain": len(inside),
        "calibration_out_of_domain": outside,
        "pairs": hits,
    }


def _max_feasible_band(artifact: dict, thresholds, calibration: dict, rate_max: float):
    """满足未定比上限所允许的最大误差带（供'换更精参数'诊断）。"""
    steps = artifact_steps(artifact)
    inside, _ = _calibration_pairs(artifact, calibration)
    total = len(inside) * len(thresholds)
    if total == 0:
        return 0.0
    dists = []
    for code, r in inside:
        y_code, _ = evaluate_code(artifact, code)
        score = y_code * float(steps.output) + r
        for t in thresholds:
            dists.append(abs(score - t))
    dists.sort()
    allowed = int(rate_max * total + 1e-12)
    if allowed >= total:
        return float("inf")
    return dists[allowed]


def judge(artifact: dict, profile: dict, thresholds, calibration: dict,
          matrix=None) -> dict:
    """接入判断：对制品独立重新认证，给出准入或明确拒绝依据。

    profile: {"board","segment_limit","uniform_max_abs","undecided_rate_max"}。
    返回判断记录（含制品身份、失败项与仍能支持的范围）。
    """
    ref = Reference(artifact["target"])
    steps = artifact_steps(artifact)
    segments = artifact_segments(artifact)
    domain = artifact["input_domain"]
    cert_error, bottleneck = certify(ref, steps, segments, domain)
    band = cert_error + float(steps.output) / 2.0
    failures = []

    used = len(segments)
    if used > profile["segment_limit"]:
        failures.append({
            "item": "segment_limit",
            "required": profile["segment_limit"],
            "actual": used,
            "detail": "非空线段数超过板卡段数预算",
        })
    if cert_error > profile["uniform_max_abs"]:
        failures.append({
            "item": "uniform_max_abs",
            "required": profile["uniform_max_abs"],
            "actual": cert_error,
            "bottleneck": bottleneck,
            "detail": "全域认证误差超过申明上限（覆盖整个申报有效域）",
        })
    undecided = _undecided_report(artifact, band, thresholds, calibration)
    if undecided["total_pairs"] == 0 and thresholds:
        failures.append({
            "item": "calibration_coverage",
            "required": 1,
            "actual": 0,
            "detail": "申报域内没有校准样本，无法评估报警侧未定比",
        })
    elif undecided["rate"] > profile["undecided_rate_max"]:
        failures.append({
            "item": "undecided_rate",
            "required": profile["undecided_rate_max"],
            "actual": undecided["rate"],
            "detail": "报警侧不确定比率超过上限，过门限样本须送人工复核",
        })

    supported = {
        "segments_used": used,
        "cert_error": cert_error,
        "exec_band": band,
        "calibration_in_domain": undecided["calibration_in_domain"],
        "calibration_out_of_domain": undecided["calibration_out_of_domain"],
    }
    if any(f["item"] == "uniform_max_abs" for f in failures) and matrix is not None:
        proposal, trace = shrink_to_feasible(matrix, profile["segment_limit"],
                                             profile["uniform_max_abs"])
        if proposal is not None:
            sub_domain = [proposal.domain_codes[0] * float(steps.input),
                          proposal.domain_codes[1] * float(steps.input)]
            sub_artifact = build_artifact(artifact["target"], sub_domain, steps,
                                          proposal.segments, proposal.domain_codes)
            sub_band = proposal.cert_error + float(steps.output) / 2.0
            sub_und = _undecided_report(sub_artifact, sub_band, thresholds, calibration)
            supported["shrunk_domain"] = {
                "domain_codes": list(proposal.domain_codes),
                "domain": sub_domain,
                "segments_used": proposal.used_segments,
                "cert_error": proposal.cert_error,
                "undecided_rate": sub_und["rate"],
                "undecided_rate_ok": sub_und["rate"] <= profile["undecided_rate_max"],
            }
        supported["shrink_trace"] = trace
    if any(f["item"] == "undecided_rate" for f in failures):
        feasible_band = _max_feasible_band(artifact, thresholds, calibration,
                                           profile["undecided_rate_max"])
        diag = {"feasible_band": feasible_band}
        need = 2.0 * (feasible_band - cert_error)
        if need <= 0:
            diag["detail"] = ("即使输出取整为零，当前曲线误差也不足以把未定比压到上限；"
                              "需要更精的曲线参数或调整报警阈值")
        else:
            diag["required_output_step"] = need
            diag["current_output_step"] = float(steps.output)
            diag["detail"] = ("需要更细的输出步宽（可用独立资料换更精参数），"
                              "或调整报警阈值")
        supported["refinement"] = diag

    record = {
        "format": JUDGMENT_FORMAT,
        "artifact": artifact_id(artifact),
        "profile": dict(profile),
        "thresholds": [float(t) for t in thresholds],
        "calibration_sha256": hashlib.sha256(
            json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "cert_error": cert_error,
        "exec_band": band,
        "undecided": undecided,
        "decision": "reject" if failures else "admit",
        "failures": failures,
        "supported": supported,
    }
    return record


def judgment_id(record: dict) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=True, allow_nan=False).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def _check_binding(artifact: dict, judgment: dict):
    if judgment.get("format") != JUDGMENT_FORMAT:
        raise ValueError("判断记录格式不符")
    if judgment.get("artifact") != artifact_id(artifact):
        raise ValueError("运行读到的制品不是通过判断的那份，拒绝执行")
    # 对读到的制品独立重新认证，核对判断记录误差带确实属于这份制品
    ref = Reference(artifact["target"])
    steps = artifact_steps(artifact)
    cert, _ = certify(ref, steps, artifact_segments(artifact),
                      artifact["input_domain"])
    band = cert + float(steps.output) / 2.0
    if abs(cert - judgment["cert_error"]) > 1e-12 or abs(band - judgment["exec_band"]) > 1e-12:
        raise ValueError("判断记录的误差带与读到的制品不符，拒绝执行")


def execute(artifact: dict, judgment: dict, codes, residuals) -> dict:
    """运行时算子：量化激活 + 有符号残差累加，返回分数与同侧保证。

    制品未通过判断时，不做任何自动分拣，全部送人工复核。
    """
    _check_binding(artifact, judgment)
    steps = artifact_steps(artifact)
    out_step = float(steps.output)
    thresholds = judgment["thresholds"]
    band = judgment["exec_band"]
    admitted = judgment["decision"] == "admit"
    rows = []
    for code, r in zip(codes, residuals):
        y_code, saturated = evaluate_code(artifact, int(code))
        score = y_code * out_step + float(r)
        row = {"code": int(code), "residual": float(r), "score": score}
        if not admitted:
            row.update(verdict="review", reason="制品未通过判断，禁止自动分拣")
        elif saturated:
            row.update(verdict="review", reason="输入超出申报域（饱和），无误差保证")
        else:
            sides, guaranteed = {}, True
            for t in thresholds:
                if _straddle(score, band, t):
                    guaranteed = False
                    sides[str(t)] = "undecided"
                else:
                    sides[str(t)] = "alarm" if score >= t else "clear"
            row["thresholds"] = sides
            row["same_side_guaranteed"] = guaranteed
            if guaranteed:
                alarms = [t for t in thresholds if sides[str(t)] == "alarm"]
                row.update(verdict="auto", alarms=alarms)
            else:
                row.update(verdict="review", reason="误差带跨过报警阈值")
        rows.append(row)
    summary = {
        "total": len(rows),
        "auto": sum(1 for r in rows if r["verdict"] == "auto"),
        "review": sum(1 for r in rows if r["verdict"] == "review"),
    }
    return {"artifact": judgment["artifact"], "judgment": judgment_id(judgment),
            "decision": judgment["decision"], "rows": rows, "summary": summary}


def sensitivity(artifact: dict, judgment: dict, inputs, cotangents, residuals) -> dict:
    """训练侧敏感性：曲线自身梯度 × 余切，附训练可用性标志。

    饱和区：值按板卡钳位、梯度按训练协议置 0；误差带跨门限的样本
    trainable=False，须人工复核后再决定是否参与量化感知微调。
    """
    _check_binding(artifact, judgment)
    thresholds = judgment["thresholds"]
    band = judgment["exec_band"]
    rows = []
    for x, cot, r in zip(inputs, cotangents, residuals):
        x = float(x)
        deriv, saturated, node = curve_derivative(artifact, x)
        value = curve_value(artifact, x)
        score = value + float(r)
        straddled = [t for t in thresholds if _straddle(score, band, t)]
        trainable = (not saturated) and (not straddled)
        row = {
            "x": x,
            "cotangent": float(cot),
            "curve_value": value,
            "derivative": deriv,
            "grad": float(cot) * deriv,
            "saturated": saturated,
            "node": node,
            "trainable": trainable,
        }
        if saturated:
            row["reason"] = "饱和区：数值按板卡钳位，梯度按训练协议置 0"
        elif straddled:
            row["reason"] = "误差带跨过报警阈值 " + ",".join(str(t) for t in straddled)
        rows.append(row)
    return {
        "artifact": judgment["artifact"],
        "judgment": judgment_id(judgment),
        "artifact_admitted": judgment["decision"] == "admit",
        "rows": rows,
        "summary": {
            "total": len(rows),
            "trainable": sum(1 for r in rows if r["trainable"]),
            "saturated": sum(1 for r in rows if r["saturated"]),
        },
    }
