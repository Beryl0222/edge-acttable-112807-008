"""curveops 的协议与链路测试：制备、认证、判断、执行、敏感性与制品身份。"""
import copy
import json
import unittest
from pathlib import Path

import numpy

import materials
from curveops.artifact import (Store, artifact_id, artifact_segments,
                               validate_artifact)
from curveops.fit import CostMatrix, Steps, certify
from curveops.ops import (curve_derivative, curve_value, evaluate_code, execute,
                          judge, sensitivity)
from curveops.reference import Reference
from curveops.service import request_from_capture, submit

ROOT = Path(__file__).resolve().parent.parent


def _request():
    capture = materials.manifest()
    tensors = {name: materials.read(name) for name in capture["tensors"]}
    return request_from_capture(capture, tensors)


class PrepareTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = _request()
        cls.results = submit(cls.request)
        cls.store = Store(ROOT / "artifacts")
        cls.lite = cls.store.load(cls.results["artifacts"]["lite"]["id"])
        cls.full = cls.store.load(cls.results["artifacts"]["full"]["id"])

    def test_artifact_coefficients_are_integers(self):
        for artifact in (self.lite, self.full):
            for row in artifact["segments"]:
                self.assertTrue(all(type(v) is int for v in row))
            self.assertTrue(all(type(v) is int for v in artifact["domain_codes"]))

    def test_certified_error_covers_whole_domain(self):
        """认证上界必须覆盖整个申报域，而非只查校准点。"""
        ref = Reference(self.lite["target"])
        steps = Steps(*self.lite["decode_steps"])
        lo, hi = self.lite["input_domain"]
        grid = numpy.linspace(lo, hi, 200001)
        actual = numpy.abs(
            numpy.array([curve_value(self.lite, float(x)) for x in grid])
            - ref.value(grid)).max()
        cert, _ = certify(ref, steps, artifact_segments(self.lite), (lo, hi))
        self.assertLessEqual(actual, cert)
        self.assertLess(cert, actual + 0.01)  # 上界不应过于保守

    def test_board_execution_within_exec_band(self):
        """板端整数执行（含输出取整）与参考曲线之差不超过执行误差带。"""
        ref = Reference(self.lite["target"])
        band = self.results["artifacts"]["lite"]["cert_error"] + 0.0625 / 2
        for code in range(-40, 49):
            y_code, sat = evaluate_code(self.lite, code)
            self.assertFalse(sat)
            err = abs(y_code * 0.0625 - ref.value(numpy.float64(code * 0.125)))
            self.assertLessEqual(err, band + 1e-9)

    def test_lite_admitted_full_rejected_with_named_items(self):
        arts = self.results["artifacts"]
        self.assertEqual(arts["lite"]["decision"], "admit")
        self.assertEqual(arts["full"]["decision"], "reject")
        # 拒绝依据必须指明失败项：full 的段预算达不到申明误差
        runtime = [q for q in self.results["queries"] if q["type"] == "runtime"
                   and q["board"] == "full"][0]
        items = {f["item"] for f in runtime["failures"]}
        self.assertIn("uniform_max_abs", items)
        self.assertIn("undecided_rate", items)
        # 仍能支持什么：收缩后的可服务区间
        sub = runtime["supported"]["shrunk_domain"]
        self.assertLessEqual(sub["cert_error"], 0.025)
        self.assertGreater(sub["domain"][0], -5.0)

    def test_full_error_infeasible_at_declared_domain(self):
        """域左端 x=-5 的参考值离输出网格最近也有 ~0.029，full 必然失败。"""
        ref = Reference("silu")
        gap = abs(ref.value(numpy.float64(-5.0)) / 0.0625
                  - round(ref.value(numpy.float64(-5.0)) / 0.0625)) * 0.0625
        self.assertGreater(gap, 0.025)


class ArtifactIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = submit(_request())
        cls.store = Store(ROOT / "artifacts")
        cls.lite = cls.store.load(cls.results["artifacts"]["lite"]["id"])

    def test_store_roundtrip_identity(self):
        ident = self.store.save(self.lite)
        self.assertEqual(ident, artifact_id(self.lite))
        self.assertEqual(self.store.load(ident), self.lite)

    def test_hidden_float_network_rejected(self):
        fake = copy.deepcopy(self.lite)
        fake["float_curve"] = [0.0, 1.0]  # 隐藏的浮点网络
        with self.assertRaises(ValueError):
            validate_artifact(fake)
        fake2 = copy.deepcopy(self.lite)
        fake2["segments"][0][1] = 0.0  # 浮点系数冒充整数
        with self.assertRaises(ValueError):
            validate_artifact(fake2)

    def test_tampered_artifact_fails_identity(self):
        ident = artifact_id(self.lite)
        tampered = copy.deepcopy(self.lite)
        tampered["segments"][0][2] += 1
        path = self.store.path_for(ident)
        path.write_text(json.dumps(tampered), encoding="utf-8")
        try:
            with self.assertRaises(ValueError):
                self.store.load(ident)
        finally:
            self.store.save(self.lite)  # 恢复

    def test_execute_checks_judgment_binding(self):
        lite_j = self._judgment("lite")
        full = self.store.load(self.results["artifacts"]["full"]["id"])
        with self.assertRaises(ValueError):
            execute(full, lite_j, [0], [0.0])
        # 篡改判断记录里的误差带同样被拒绝
        tampered = copy.deepcopy(lite_j)
        tampered["exec_band"] *= 0.5
        with self.assertRaises(ValueError):
            execute(self.lite, tampered, [0], [0.0])

    def _judgment(self, board):
        req = _request()
        profile = [p for p in req["profiles"] if p["board"] == board][0]
        artifact = self.lite if board == "lite" else self.full
        return judge(artifact, profile, req["runtime_thresholds"],
                     req["calibration"])


class ExecuteTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = _request()
        cls.results = submit(cls.request)
        cls.store = Store(ROOT / "artifacts")
        cls.lite = cls.store.load(cls.results["artifacts"]["lite"]["id"])
        cls.full = cls.store.load(cls.results["artifacts"]["full"]["id"])
        profile = [p for p in cls.request["profiles"] if p["board"] == "lite"][0]
        cls.lite_judgment = judge(cls.lite, profile,
                                  cls.request["runtime_thresholds"],
                                  cls.request["calibration"])

    def test_manual_integer_evaluation(self):
        # code=4 (x=0.5)：段 [4,5,231]，y_code = 5 + round(231*0/128) = 5
        y_code, sat = evaluate_code(self.lite, 4)
        self.assertEqual((y_code, sat), (5, False))
        # code=8 (x=1.0)：y_code = 5 + round(231*4/128) = 5 + 7 = 12
        y_code, _ = evaluate_code(self.lite, 8)
        self.assertEqual(y_code, 12)
        # code=0 (x=0)：段 [-2,-2,143]，y_code = -2 + round(143*2/128) = 0
        y_code, _ = evaluate_code(self.lite, 0)
        self.assertEqual(y_code, 0)

    def test_runtime_rows_and_review_routing(self):
        out = [q for q in self.results["queries"] if q["type"] == "runtime"
               and q["board"] == "lite"][0]
        self.assertEqual(out["summary"]["auto"] + out["summary"]["review"], 11)
        self.assertGreater(out["summary"]["review"], 0)
        for row in out["rows"]:
            if row["verdict"] == "auto":
                self.assertTrue(row["same_side_guaranteed"])
            else:
                self.assertIn("reason", row)
        # x=0 残差 0.11：分数 0.11，误差带跨过 0.12，必须送复核而不是按中心值分拣
        row0 = [r for r in out["rows"] if r["code"] == 0 and abs(r["residual"] - 0.11) < 1e-9][0]
        self.assertEqual(row0["verdict"], "review")

    def test_rejected_artifact_routes_all_to_review(self):
        profile = [p for p in self.request["profiles"] if p["board"] == "full"][0]
        record = judge(self.full, profile, self.request["runtime_thresholds"],
                       self.request["calibration"])
        self.assertEqual(record["decision"], "reject")
        out = execute(self.full, record, [0, 8], [0.0, 0.0])
        self.assertEqual(out["summary"]["auto"], 0)
        self.assertTrue(all(r["verdict"] == "review" for r in out["rows"]))

    def test_equality_triggers_alarm_side(self):
        # code=0 残差 0 -> 分数 0.0；用真实误差带构造恰好等于阈值的边界
        band = self.lite_judgment["exec_band"]
        record = copy.deepcopy(self.lite_judgment)
        record["thresholds"] = [band]  # 带上界恰好等于阈值 -> 不确定
        out = execute(self.lite, record, [0], [0.0])
        self.assertEqual(out["rows"][0]["verdict"], "review")
        record["thresholds"] = [band + 1e-9]
        out = execute(self.lite, record, [0], [0.0])
        self.assertEqual(out["rows"][0]["verdict"], "auto")
        self.assertEqual(out["rows"][0]["alarms"], [])
        record["thresholds"] = [-band]  # 带下界等于阈值 -> 报警侧确定
        out = execute(self.lite, record, [0], [0.0])
        self.assertEqual(out["rows"][0]["verdict"], "auto")
        self.assertEqual(out["rows"][0]["alarms"], [-band])

    def test_saturated_input_goes_to_review(self):
        out = execute(self.lite, self.lite_judgment, [100], [0.0])
        self.assertEqual(out["rows"][0]["verdict"], "review")
        self.assertIn("饱和", out["rows"][0]["reason"])


class SensitivityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.request = _request()
        cls.results = submit(cls.request)
        cls.store = Store(ROOT / "artifacts")
        cls.lite = cls.store.load(cls.results["artifacts"]["lite"]["id"])
        profile = [p for p in cls.request["profiles"] if p["board"] == "lite"][0]
        cls.judgment = judge(cls.lite, profile, cls.request["runtime_thresholds"],
                             cls.request["calibration"])

    def test_one_sided_derivative_convention(self):
        # x=0.5 是断点：从右侧求导 -> 段 [4,5,228]
        deriv, sat, node = curve_derivative(self.lite, 0.5)
        self.assertFalse(sat)
        self.assertAlmostEqual(deriv, 228 / 256)
        self.assertEqual(node["x_code"], 4)
        # 域右端取左侧：x=6.0 -> 末段斜率 271/256
        deriv, sat, _ = curve_derivative(self.lite, 6.0)
        self.assertAlmostEqual(deriv, 271 / 256)
        # 域左端 x=-5 -> 首段（其右侧即首段自身）
        deriv, _, _ = curve_derivative(self.lite, -5.0)
        self.assertAlmostEqual(deriv, -18 / 256)

    def test_saturation_gradient_zero_for_training(self):
        deriv, sat, node = curve_derivative(self.lite, 7.0)
        self.assertTrue(sat)
        self.assertEqual(deriv, 0.0)
        self.assertIsNone(node)
        # 饱和区数值仍按板卡钳位
        self.assertAlmostEqual(curve_value(self.lite, 7.0),
                               curve_value(self.lite, 6.0))

    def test_sensitivity_rows_and_trainable_flag(self):
        out = [q for q in self.results["queries"] if q["type"] == "sensitivity"][0]
        self.assertEqual(out["summary"]["total"], 11)
        for row in out["rows"]:
            self.assertAlmostEqual(row["grad"], row["cotangent"] * row["derivative"])
            if not row["trainable"]:
                self.assertIn("reason", row)
        # 余切为 0 的样本梯度为 0（x=0.5, cotangent=0）
        row = out["rows"][7]
        self.assertEqual(row["grad"], 0.0)


class ServiceTest(unittest.TestCase):
    def test_all_capture_queries_answered(self):
        results = submit(_request())
        kinds = [q["type"] for q in results["queries"]]
        self.assertEqual(kinds, ["runtime", "fit-domain", "runtime",
                                 "sensitivity", "change-thresholds"])

    def test_fit_domain_reports_named_failure(self):
        out = [q for q in submit(_request())["queries"]
               if q["type"] == "fit-domain"][0]
        self.assertEqual(out["decision"], "reject")
        self.assertEqual(out["failures"][0]["item"], "undecided_rate")
        self.assertIn("refinement", out["supported"])

    def test_change_thresholds_rejudges(self):
        out = [q for q in submit(_request())["queries"]
               if q["type"] == "change-thresholds"][0]
        self.assertEqual(out["thresholds"], [0.11, 0.2])
        self.assertEqual(out["reports"]["lite"]["decision"], "admit")
        self.assertEqual(out["reports"]["full"]["decision"], "reject")

    def test_submit_new_profile_and_analysis(self):
        """提交方可以给出新的段数/误差档位与新的分析请求。"""
        req = _request()
        req["profiles"].append({"board": "micro", "segment_limit": 3,
                                "uniform_max_abs": 0.08, "undecided_rate_max": 0.5})
        req["queries"] = [["runtime", "micro", "board_codes"],
                          ["fit-domain", "micro", [-2.0, 2.0]]]
        results = submit(req)
        self.assertIn("micro", results["artifacts"])
        runtime = results["queries"][0]
        self.assertIn(runtime["decision"], ("admit", "reject"))
        fit_domain = results["queries"][1]
        self.assertLessEqual(fit_domain["cert_error"], 0.08)

    def test_fit_domain_off_grid_rejected_cleanly(self):
        req = _request()
        req["queries"] = [["fit-domain", "lite", [-2.1, 2.0]]]
        out = submit(req)["queries"][0]
        self.assertEqual(out["decision"], "reject")
        self.assertEqual(out["failures"][0]["item"], "domain_not_representable")

    def test_elu_target_supported(self):
        req = _request()
        req["target"] = "elu"
        req["queries"] = []
        results = submit(req)
        self.assertIn("lite", results["artifacts"])


if __name__ == "__main__":
    unittest.main()
