"""curveops：可微激活近似的分段制品、算子执行与接入判断。

公开入口：
- submit(request)        一次配方提交（制备 + 判断 + 分析请求）
- run_capture(...)       按采集清单执行
- Store                  制品按身份存取（加载即校验，拒绝浮点冒充）
- judge/execute/sensitivity  单项判断、板端执行、训练敏感性
"""
from .artifact import Store, artifact_id, build_artifact, validate_artifact
from .fit import CostMatrix, Steps, certify
from .ops import (curve_derivative, curve_value, evaluate_code, execute, judge,
                  judgment_id, sensitivity)
from .reference import Reference
from .service import request_from_capture, run_capture, submit

__all__ = [
    "CostMatrix", "Reference", "Steps", "Store", "artifact_id", "build_artifact",
    "certify", "curve_derivative", "curve_value", "evaluate_code", "execute",
    "judge", "judgment_id", "request_from_capture", "run_capture", "sensitivity",
    "submit", "validate_artifact",
]
