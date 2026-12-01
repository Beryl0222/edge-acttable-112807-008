"""配方提交入口：把曲线制备、算子执行与接入判断接成一次提交。

submit(request) 接收一次配方提交（参考激活、申报域、decode_steps、
板卡档位的误差/段数/未定比要求、校准集、阈值与分析请求），对每个
档位给出可用结果或明确拒绝依据。run_capture 读取采集清单（如
samples/capture.json）并顺序执行其中的 queries。
"""
from __future__ import annotations

from pathlib import Path

from .artifact import Store, build_artifact
from .fit import CostMatrix, Steps
from .ops import execute, judge, judgment_id, sensitivity
from .reference import Reference

DEFAULT_STORE = Path(__file__).resolve().parent.parent / "artifacts"


def _profile_dict(row) -> dict:
    if isinstance(row, dict):
        return dict(row)
    board, limit, uniform, rate = row
    return {
        "board": board,
        "segment_limit": int(limit),
        "uniform_max_abs": float(uniform),
        "undecided_rate_max": float(rate),
    }


def _prepare(profile, matrix, steps, target, domain, thresholds, calibration, store):
    """拟合一个档位 -> 制品入库 -> 接入判断。"""
    fit = matrix.fit(matrix.c0, matrix.c1, profile["segment_limit"])
    artifact = build_artifact(target, domain, steps, fit.segments, fit.domain_codes)
    ident = store.save(artifact)
    record = judge(artifact, profile, thresholds, calibration, matrix=matrix)
    return {
        "artifact": artifact,
        "artifact_id": ident,
        "judgment": record,
        "judgment_id": judgment_id(record),
    }


def _tensor(request, name):
    try:
        return request["tensors"][name]
    except KeyError:
        raise ValueError(f"提交中缺少张量 {name!r}")


def _run_query(query, request, prepared, matrix, steps, store):
    kind = query[0]
    profiles = {p["board"]: p for p in request["profiles"]}
    thresholds = request["runtime_thresholds"]
    calibration = request["calibration"]

    if kind == "runtime":
        _, board, tensor_name = query
        prep = prepared[board]
        record = prep["judgment"]
        out = {"type": "runtime", "board": board, "artifact": prep["artifact_id"],
               "judgment": prep["judgment_id"], "decision": record["decision"]}
        if record["decision"] != "admit":
            out["failures"] = record["failures"]
            out["supported"] = record["supported"]
            return out
        tensor = _tensor(request, tensor_name)
        artifact = store.load(prep["artifact_id"])  # 设备端按制品身份加载
        result = execute(artifact, record, tensor["data"],
                         calibration["residuals"])
        out["summary"] = result["summary"]
        out["rows"] = result["rows"]
        return out

    if kind == "fit-domain":
        _, board, sub = query
        profile = profiles[board]
        sub_domain = [float(sub[0]), float(sub[1])]
        try:
            c_lo, c_hi = steps.code_of(sub_domain[0]), steps.code_of(sub_domain[1])
            fit = matrix.fit(c_lo, c_hi, profile["segment_limit"])
        except ValueError as exc:
            return {"type": "fit-domain", "board": board, "domain": sub_domain,
                    "decision": "reject",
                    "failures": [{"item": "domain_not_representable",
                                  "detail": str(exc)}]}
        artifact = build_artifact(request["target"], sub_domain, steps,
                                  fit.segments, fit.domain_codes)
        ident = store.save(artifact)
        record = judge(artifact, profile, thresholds, calibration, matrix=matrix)
        return {"type": "fit-domain", "board": board, "domain": sub_domain,
                "artifact": ident, "judgment": judgment_id(record),
                "decision": record["decision"], "cert_error": record["cert_error"],
                "undecided_rate": record["undecided"]["rate"],
                "failures": record["failures"], "supported": record["supported"]}

    if kind == "sensitivity":
        _, board, tensor_name = query
        prep = prepared[board]
        tensor = _tensor(request, tensor_name)
        cotangent = _tensor(request, "cotangent")
        artifact = store.load(prep["artifact_id"])  # 微调端从同一制品定导数与结点
        result = sensitivity(artifact, prep["judgment"], tensor["data"],
                             cotangent["data"], calibration["residuals"])
        return {"type": "sensitivity", "board": board,
                "artifact": prep["artifact_id"], "judgment": prep["judgment_id"],
                "artifact_admitted": result["artifact_admitted"],
                "summary": result["summary"], "rows": result["rows"]}

    if kind == "change-thresholds":
        new_thresholds = [float(t) for t in query[1]]
        reports = {}
        for board, prep in prepared.items():
            profile = profiles[board]
            artifact = store.load(prep["artifact_id"])
            record = judge(artifact, profile, new_thresholds, calibration,
                           matrix=matrix)
            reports[board] = {
                "judgment": judgment_id(record),
                "decision": record["decision"],
                "undecided_rate": record["undecided"]["rate"],
                "failures": record["failures"],
            }
        return {"type": "change-thresholds", "thresholds": new_thresholds,
                "reports": reports}

    raise ValueError(f"未知分析请求类型 {kind!r}")


def submit(request: dict, store=None) -> dict:
    """一次配方提交：制备所有档位制品，执行分析请求，返回结果或拒绝依据。"""
    store = store or Store(DEFAULT_STORE)
    target = request["target"]
    domain = request["input_domain"]
    steps = Steps(*request["decode_steps"])
    ref = Reference(target)
    thresholds = [float(t) for t in request["runtime_thresholds"]]
    calibration = request["calibration"]
    if len(calibration["inputs"]) != len(calibration["residuals"]):
        raise ValueError("校准集输入与残差长度不一致")

    matrix = CostMatrix(ref, domain, steps)
    prepared = {}
    for raw in request["profiles"]:
        profile = _profile_dict(raw)
        prepared[profile["board"]] = _prepare(
            profile, matrix, steps, target, domain, thresholds, calibration, store)

    results = {
        "artifacts": {
            board: {
                "id": prep["artifact_id"],
                "judgment": prep["judgment_id"],
                "decision": prep["judgment"]["decision"],
                "cert_error": prep["judgment"]["cert_error"],
                "segments_used": prep["judgment"]["supported"]["segments_used"],
            }
            for board, prep in prepared.items()
        },
        "queries": [],
    }
    for query in request.get("queries", []):
        results["queries"].append(
            _run_query(query, request, prepared, matrix, steps, store))
    return results


def request_from_capture(capture: dict, tensors: dict) -> dict:
    """把采集清单与张量装配成一次配方提交。"""
    return {
        "target": capture["target"],
        "input_domain": capture["input_domain"],
        "decode_steps": capture["decode_steps"],
        "runtime_thresholds": capture["runtime_thresholds"],
        "profiles": [_profile_dict(row) for row in capture["profiles"]],
        "calibration": {
            "inputs": [float(v) for v in tensors["train"]],
            "residuals": [float(v) for v in tensors["residual"]],
        },
        "tensors": {
            "board_codes": {"kind": "codes",
                            "data": [int(v) for v in tensors["board_codes"]]},
            "train": {"kind": "values",
                      "data": [float(v) for v in tensors["train"]]},
            "cotangent": {"kind": "values",
                          "data": [float(v) for v in tensors["cotangent"]]},
        },
        "queries": [list(q) for q in capture["queries"]],
    }


def run_capture(capture: dict, tensors: dict, store=None) -> dict:
    return submit(request_from_capture(capture, tensors), store=store)
