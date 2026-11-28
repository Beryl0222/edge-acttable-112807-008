"""核对采集端提供的样本协议。"""
import unittest

import numpy

from materials import manifest, read


class CaptureTest(unittest.TestCase):
    def test_capture_examples(self):
        events = manifest()
        tensors = {name: read(name) for name in events['tensors']}
        self.assertTrue(len(tensors["train"]) == len(tensors["residual"]))
        self.assertTrue(events["profiles"][0][1] < events["profiles"][1][1])
        self.assertTrue(((tensors["train"] <= 0) & (tensors["residual"] > 0)).any())
