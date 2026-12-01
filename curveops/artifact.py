"""制品：整数系数分段曲线的规范表示、身份哈希、校验与按身份存取。

制品只含整数系数（断点码、输出码、斜率码）与精确十进制步宽字符串；
校验拒绝任何浮点系数或多余字段，保证整数板卡不可能被隐藏的浮点
网络冒充。制品身份 = 规范 JSON 的 sha256，加载时重新计算并比对。
"""
from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from .fit import Segment, Steps

FORMAT = "curveops.pwl/1"
FIELDS = {"format", "target", "input_domain", "decode_steps", "domain_codes", "segments"}


def build_artifact(target: str, domain, steps: Steps, segments, domain_codes) -> dict:
    return {
        "format": FORMAT,
        "target": target,
        "input_domain": [float(domain[0]), float(domain[1])],
        "decode_steps": steps.as_strings(),
        "domain_codes": [int(domain_codes[0]), int(domain_codes[1])],
        "segments": [seg.as_list() for seg in segments],
    }


def canonical(artifact: dict) -> bytes:
    return json.dumps(artifact, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("ascii")


def artifact_id(artifact: dict) -> str:
    return hashlib.sha256(canonical(artifact)).hexdigest()


def _is_int(value) -> bool:
    return type(value) is int


def validate_artifact(doc) -> dict:
    """严格校验制品文档；任何浮点系数或未知字段都视为冒充并拒绝。"""
    if not isinstance(doc, dict):
        raise ValueError("制品必须是 JSON 对象")
    unknown = set(doc) - FIELDS
    if unknown:
        raise ValueError(f"制品含未申报字段 {sorted(unknown)}，拒绝加载")
    missing = FIELDS - set(doc)
    if missing:
        raise ValueError(f"制品缺少字段 {sorted(missing)}")
    if doc["format"] != FORMAT:
        raise ValueError(f"制品格式不符: {doc['format']!r}")
    if doc["target"] not in ("silu", "elu"):
        raise ValueError(f"未知参考激活 {doc['target']!r}")
    steps = doc["decode_steps"]
    if (not isinstance(steps, list) or len(steps) != 3
            or any(not isinstance(v, str) for v in steps)):
        raise ValueError("decode_steps 必须是三个十进制字符串")
    parsed = [Fraction(v) for v in steps]
    if min(parsed) <= 0:
        raise ValueError("decode_steps 必须为正")
    domain_codes = doc["domain_codes"]
    if (not isinstance(domain_codes, list) or len(domain_codes) != 2
            or not all(_is_int(v) for v in domain_codes)
            or domain_codes[1] <= domain_codes[0]):
        raise ValueError("domain_codes 必须是两个递增整数")
    domain = doc["input_domain"]
    if not isinstance(domain, list) or len(domain) != 2:
        raise ValueError("input_domain 必须是两个数")
    for end, code in zip(domain, domain_codes):
        if not isinstance(end, (int, float)) or isinstance(end, bool):
            raise ValueError("input_domain 端点必须是数")
        if Fraction(str(end)) != Fraction(code) * parsed[0]:
            raise ValueError("input_domain 与 domain_codes×输入步宽不一致")
    segments = doc["segments"]
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments 必须是非空列表")
    last_x = None
    for row in segments:
        if not isinstance(row, list) or len(row) != 3 or not all(_is_int(v) for v in row):
            raise ValueError("每段必须是 [x_code, y0_code, m_code] 三个整数")
        if last_x is not None and row[0] <= last_x:
            raise ValueError("段起点码必须严格递增")
        last_x = row[0]
    if segments[0][0] != domain_codes[0]:
        raise ValueError("首段必须起于域左端")
    if segments[-1][0] >= domain_codes[1]:
        raise ValueError("末段起点必须早于域右端")
    return doc


def artifact_steps(artifact: dict) -> Steps:
    return Steps(*artifact["decode_steps"])


def artifact_segments(artifact: dict):
    return [Segment(int(x), int(y), int(m)) for x, y, m in artifact["segments"]]


class Store:
    """按身份存取制品的目录。读回时重新校验并核对身份。"""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, ident: str) -> Path:
        return self.directory / (ident + ".json")

    def save(self, artifact: dict) -> str:
        validate_artifact(artifact)
        ident = artifact_id(artifact)
        self.path_for(ident).write_bytes(canonical(artifact))
        return ident

    def load(self, ident: str) -> dict:
        doc = json.loads(self.path_for(ident).read_text(encoding="utf-8"))
        validate_artifact(doc)
        if artifact_id(doc) != ident:
            raise ValueError(f"制品身份不符：读到的内容哈希不是 {ident}")
        return doc
