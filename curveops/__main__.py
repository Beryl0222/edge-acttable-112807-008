"""命令行：执行采集清单或提交新配方。

用法：
    python3 -m curveops                      执行 samples/capture.json
    python3 -m curveops capture <清单.json>   执行指定采集清单
    python3 -m curveops submit <配方.json>    提交新配方（新的误差/段数/分析请求）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from materials import manifest, read  # noqa: E402

from curveops.service import request_from_capture, submit  # noqa: E402


def main():
    parser = argparse.ArgumentParser(prog="curveops", description=__doc__)
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("run", help="执行 samples/capture.json（默认）")
    p_cap = sub.add_parser("capture", help="执行指定采集清单")
    p_cap.add_argument("path")
    p_sub = sub.add_parser("submit", help="提交新配方 JSON")
    p_sub.add_argument("path")
    args = parser.parse_args()

    if args.cmd == "submit":
        request = json.loads(Path(args.path).read_text(encoding="utf-8"))
    elif args.cmd == "capture":
        capture = json.loads(Path(args.path).read_text(encoding="utf-8"))
        tensors = {name: read(name) for name in capture["tensors"]}
        request = request_from_capture(capture, tensors)
    else:
        capture = manifest()
        tensors = {name: read(name) for name in capture["tensors"]}
        request = request_from_capture(capture, tensors)

    results = submit(request)
    print("== 制品与判断 ==")
    for board, info in results["artifacts"].items():
        print(f"  档位 {board}: 制品 {info['id'][:16]}… 段数 {info['segments_used']}"
              f" 认证误差 {info['cert_error']:.5f} 判定 {info['decision']}")
    print("== 分析请求 ==")
    for out in results["queries"]:
        kind = out["type"]
        if kind == "runtime":
            print(f"  runtime/{out['board']}: 判定 {out['decision']}"
                  + (f" 自动 {out['summary']['auto']} 复核 {out['summary']['review']}"
                     if "summary" in out else ""))
            for f in out.get("failures", []):
                print(f"    拒绝项 {f['item']}: 要求 {f['required']} 实际 {f['actual']:.5f}"
                      if isinstance(f["actual"], float) else
                      f"    拒绝项 {f['item']}: 要求 {f['required']} 实际 {f['actual']}")
            supported = out.get("supported", {})
            if "shrunk_domain" in supported:
                sub = supported["shrunk_domain"]
                print(f"    仍可支持: 收缩域 {sub['domain']} 认证误差 "
                      f"{sub['cert_error']:.5f} 未定比 {sub['undecided_rate']:.4f}")
        elif kind == "fit-domain":
            print(f"  fit-domain/{out['board']} {out['domain']}: 判定 {out['decision']}"
                  f" 认证误差 {out['cert_error']:.5f} 未定比 {out['undecided_rate']:.4f}")
            for f in out.get("failures", []):
                actual = f["actual"]
                actual = f"{actual:.5f}" if isinstance(actual, float) else actual
                print(f"    拒绝项 {f['item']}: 要求 {f['required']} 实际 {actual}")
        elif kind == "sensitivity":
            s = out["summary"]
            print(f"  sensitivity/{out['board']}: 制品准入 {out['artifact_admitted']}"
                  f" 可训练 {s['trainable']}/{s['total']} 饱和 {s['saturated']}")
        elif kind == "change-thresholds":
            print(f"  change-thresholds {out['thresholds']}:")
            for board, rep in out["reports"].items():
                print(f"    {board}: 判定 {rep['decision']} 未定比 {rep['undecided_rate']:.4f}")


if __name__ == "__main__":
    main()
