"""Exercise the packed MXFP8 down-projection dispatch without a CUDA runtime."""
import contextlib
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


class DownWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.stream = 1
        self.capturing = False
        self.ops = NS(allocate_workspace=Mock(side_effect=lambda *args: object()),
                      gemm=Mock(), gemm_pdl=Mock())
        cuda = NS(device=contextlib.nullcontext,
                  current_stream=lambda: self.stream,
                  is_current_stream_capturing=lambda: self.capturing)
        torch = NS(cuda=cuda, inference_mode=lambda: lambda f: f,
                   bfloat16="bf16", empty=Mock(side_effect=lambda *a, **kw: object()),
                   ops=NS(mxfp8_sm120=self.ops))
        modules = {
            "torch": torch,
            "vllm.model_executor.kernels.linear.mxfp8.Mxfp8LinearKernel":
                NS(Mxfp8LinearKernel=object, Mxfp8LinearLayerConfig=object),
            "vllm.platforms": NS(PlatformEnum=object),
            "vllm.utils.torch_utils": NS(direct_register_custom_op=None),
            "down_test.dense": NS(is_mxfp6_sm120_available=None),
        }
        path = Path(__file__).resolve().parents[1] / "src/vllm_mach/mxfp6/dense_mxfp8.py"
        spec = importlib.util.spec_from_file_location("down_test.adapter", path)
        self.adapter = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.adapter)
        self.enterContext(patch.dict(os.environ, VLLM_MACH_MXFP8_BACKEND="native",
                                     VLLM_MACH_MXFP8_PDL="0"))

    def run_gemm(self, m, shape=(2048, 6144), device=0):
        a = NS(device=device, shape=(m, shape[1]))
        weight = NS(shape=shape, T=object())
        self.adapter._packed_gemm(a, weight, object(), object())
        return self.ops.gemm.call_args.args[4:]

    def test_replay_uses_warmed_workspace_and_fresh_output(self):
        for m in range(49, 65):
            out, workspace = self.run_gemm(m)
            self.assertIsNotNone(out)
            self.assertEqual(self.ops.allocate_workspace.call_args.args[4:],
                             (out, -1, 1, 1, 0))
            self.capturing = True
            self.assertEqual(self.run_gemm(m), (None, workspace))
            self.capturing = False
        self.assertEqual(self.ops.allocate_workspace.call_count, 16)

    def test_device_stream_shape_isolation_and_no_eviction(self):
        self.capturing = True
        self.assertEqual(self.run_gemm(49), ())
        self.ops.allocate_workspace.assert_not_called()
        self.capturing = False
        first = self.run_gemm(49)[1]
        self.assertIsNot(self.run_gemm(49, device=1)[1], first)
        self.assertIsNot(self.run_gemm(50)[1], first)
        self.stream = 2
        self.assertIsNot(self.run_gemm(49)[1], first)
        self.stream = 3
        self.assertEqual(self.run_gemm(49), ())
        self.stream = 1
        self.capturing = True
        self.assertIs(self.run_gemm(49)[1], first)
        self.assertEqual(self.run_gemm(51), ())
        self.assertEqual(self.ops.allocate_workspace.call_count, 4)

    def test_other_rows_projections_and_backends_keep_their_dispatch(self):
        for m in (1, 16, 32, 48, 65, 128):
            self.assertEqual(self.run_gemm(m), ())
        for shape in ((2560, 9216), (2048, 2048), (12288, 2048)):
            self.assertEqual(self.run_gemm(49, shape), ())
        with patch.dict(os.environ, VLLM_MACH_MXFP8_PDL="1"), \
                patch.object(self.adapter, "_require_pdl_runtime"):
            self.run_gemm(32)
            self.ops.gemm_pdl.assert_called_once()
        fi = NS(autotune=lambda *a, **kw: contextlib.nullcontext(), mm_mxfp8=Mock())
        with patch.dict(os.environ, VLLM_MACH_MXFP8_BACKEND="flashinfer"), \
                patch.dict(sys.modules, flashinfer=fi):
            self.run_gemm(49)
            fi.mm_mxfp8.assert_called_once()
        self.ops.allocate_workspace.assert_not_called()
