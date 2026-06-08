#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -------------------------------------------------------------------
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for GE Python error reporting helpers."""

import ctypes
import importlib
import os
import sys
import types
import unittest
from unittest import mock


GE_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if GE_PYTHON_DIR not in sys.path:
    sys.path.insert(0, GE_PYTHON_DIR)


class FakeCFunc:
    def __init__(self, impl=None):
        self.impl = impl or (lambda *args: 0)
        self.calls = []
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        self.calls.append(args)
        return self.impl(*args)


class FakeRuntimeWrapper:
    def __init__(self):
        self.GeApiWrapper_GEInitialize = FakeCFunc()
        self.GeApiWrapper_GEFinalize = FakeCFunc()
        self.GeApiWrapper_GEGetErrorMsg = FakeCFunc(lambda: b"E10062: invalid input")
        self.GeApiWrapper_GEGetStatusDesc = FakeCFunc(lambda _status: b"Parameter invalid")

        self.GeApiWrapper_Session_CreateSession = FakeCFunc(lambda: ctypes.c_void_p(0x1234))
        self.GeApiWrapper_Session_CreateSessionWithOptions = FakeCFunc(lambda *_args: ctypes.c_void_p(0x1234))
        self.GeApiWrapper_Session_AddGraph = FakeCFunc()
        self.GeApiWrapper_Session_AddGraphWithOptions = FakeCFunc()
        self.GeApiWrapper_Session_RemoveGraph = FakeCFunc()
        self.GeApiWrapper_Session_RunGraph = FakeCFunc()
        self.GeApiWrapper_Session_RunGraphWithStreamAsync = FakeCFunc()
        self.GeApiWrapper_Session_DestroySession = FakeCFunc()
        self.GeApiWrapper_Session_RegisterDefaultAllocator = FakeCFunc()
        self.GeApiWrapper_Session_RegisterExternalAllocator = FakeCFunc()
        self.GeApiWrapper_Session_UnregisterExternalAllocator = FakeCFunc()
        self.GeApiWrapper_HasExternalAllocator = FakeCFunc(lambda _stream: False)
        self.GeApiWrapper_HasDefaultAllocator = FakeCFunc(lambda _stream: False)
        self.GeApiWrapper_IsGEInitialized = FakeCFunc(lambda: True)

        self.GeApiWrapper_OfflineCompile_BuildInitialize = FakeCFunc()
        self.GeApiWrapper_OfflineCompile_BuildFinalize = FakeCFunc()
        self.GeApiWrapper_OfflineCompile_BuildModel = FakeCFunc()
        self.GeApiWrapper_OfflineCompile_SaveModel = FakeCFunc()
        self.GeApiWrapper_OfflineCompile_BundleBuildModel = FakeCFunc()
        self.GeApiWrapper_OfflineCompile_BundleSaveModel = FakeCFunc()
        self.GeApiWrapper_ModelBuffer_Destroy = FakeCFunc()
        self.GeApiWrapper_ModelBuffer_GetLength = FakeCFunc(lambda _model: 0)


class ErrorReportingTest(unittest.TestCase):
    def setUp(self):
        self.fake_lib = FakeRuntimeWrapper()
        self._install_fake_graph_modules()
        self._clear_ge_modules()
        self.loader_patch = mock.patch(
            "ge._capi._lib_loader.load_lib_from_path", return_value=self.fake_lib
        )
        self.loader_patch.start()

    def tearDown(self):
        self.loader_patch.stop()
        self._clear_ge_modules()
        self._clear_fake_graph_modules()

    def _install_fake_graph_modules(self):
        graph_pkg = types.ModuleType("ge.graph")
        graph_mod = types.ModuleType("ge.graph.graph")
        tensor_mod = types.ModuleType("ge.graph.tensor")
        allocator_pkg = types.ModuleType("ge.allocator")

        class Graph:
            def __init__(self):
                self._handle = ctypes.c_void_p(0x5678)

        class Tensor:
            def __init__(self, handle=0x9abc):
                self._handle = ctypes.c_void_p(handle)

            @staticmethod
            def _create_from(handle):
                return Tensor(handle)

        class Allocator:
            pass

        class MemBlock:
            pass

        graph_mod.Graph = Graph
        tensor_mod.Tensor = Tensor
        allocator_pkg.Allocator = Allocator
        allocator_pkg.MemBlock = MemBlock
        graph_pkg.graph = graph_mod
        graph_pkg.tensor = tensor_mod

        sys.modules["ge.graph"] = graph_pkg
        sys.modules["ge.graph.graph"] = graph_mod
        sys.modules["ge.graph.tensor"] = tensor_mod
        sys.modules["ge.allocator"] = allocator_pkg

    def _clear_ge_modules(self):
        for module_name in (
            "ge.error",
            "ge.ge_global.geapi",
            "ge.session",
            "ge.session.session",
            "ge.offline_compile",
            "ge.offline_compile.offline_compile",
            "ge._capi.pygeapi_wrapper",
            "ge._capi.pysession_wrapper",
            "ge._capi.pyoffline_compile_wrapper",
            "ge._capi._allocator_callback_adapter",
        ):
            sys.modules.pop(module_name, None)

    def _clear_fake_graph_modules(self):
        for module_name in (
            "ge.graph",
            "ge.graph.graph",
            "ge.graph.tensor",
            "ge.allocator",
        ):
            sys.modules.pop(module_name, None)
        ge_pkg = sys.modules.get("ge")
        if ge_pkg is not None:
            for attr_name in ("graph", "allocator"):
                if hasattr(ge_pkg, attr_name):
                    delattr(ge_pkg, attr_name)

    def test_raise_ge_error_contains_status_and_errmgr_message(self):
        error_mod = importlib.import_module("ge.error")

        with self.assertRaises(error_mod.GeError) as err:
            error_mod.raise_ge_error("RunGraph", 145000, graph_id=7)

        self.assertEqual(err.exception.status_code, 145000)
        self.assertEqual(err.exception.status_desc, "Parameter invalid")
        self.assertIn("RunGraph failed", str(err.exception))
        self.assertIn("status=145000", str(err.exception))
        self.assertIn("graph_id=7", str(err.exception))
        self.assertIn("E10062: invalid input", str(err.exception))

    def test_ge_initialize_raises_ge_error(self):
        self.fake_lib.GeApiWrapper_GEInitialize.impl = lambda *_args: 145000
        error_mod = importlib.import_module("ge.error")
        geapi_mod = importlib.import_module("ge.ge_global.geapi")

        with self.assertRaisesRegex(error_mod.GeError, "GEInitialize.*E10062"):
            geapi_mod.GeApi.ge_initialize({"ge.execDeviceId": "0"})

    def test_ge_finalize_raises_ge_error(self):
        self.fake_lib.GeApiWrapper_GEFinalize.impl = lambda: 145000
        error_mod = importlib.import_module("ge.error")
        geapi_mod = importlib.import_module("ge.ge_global.geapi")

        with self.assertRaisesRegex(error_mod.GeError, "GEFinalize.*E10062"):
            geapi_mod.GeApi.ge_finalize()

    def test_add_graph_failure_uses_status_return_value(self):
        self.fake_lib.GeApiWrapper_Session_AddGraph.impl = lambda *_args: 145000
        error_mod = importlib.import_module("ge.error")
        session_mod = importlib.import_module("ge.session.session")

        session = session_mod.Session()
        with self.assertRaisesRegex(error_mod.GeError, "AddGraph.*graph_id=9.*E10062"):
            session.add_graph(9, session_mod.Graph())

    def test_run_graph_failure_uses_status_return_value(self):
        self.fake_lib.GeApiWrapper_Session_RunGraph.impl = lambda *_args: 145000
        error_mod = importlib.import_module("ge.error")
        session_mod = importlib.import_module("ge.session.session")

        session = session_mod.Session()
        with self.assertRaisesRegex(error_mod.GeError, "RunGraph.*graph_id=3.*E10062"):
            session.run_graph(3, [])

        self.assertEqual(len(self.fake_lib.GeApiWrapper_Session_RunGraph.calls[0]), 6)

    def test_run_graph_with_stream_async_failure_uses_status_return_value(self):
        self.fake_lib.GeApiWrapper_Session_RunGraphWithStreamAsync.impl = lambda *_args: 145000
        error_mod = importlib.import_module("ge.error")
        session_mod = importlib.import_module("ge.session.session")

        session = session_mod.Session()
        with self.assertRaisesRegex(error_mod.GeError, "RunGraphWithStreamAsync.*graph_id=3.*stream=0x1111.*E10062"):
            session.run_graph_with_stream_async(3, 0x1111, [])

        self.assertEqual(len(self.fake_lib.GeApiWrapper_Session_RunGraphWithStreamAsync.calls[0]), 7)

    def test_run_graph_success_accepts_empty_output_list(self):
        def run_graph_success(_session, _graph_id, _inputs, _input_num, _outputs, tensor_num):
            tensor_num._obj.value = 0
            return 0

        self.fake_lib.GeApiWrapper_Session_RunGraph.impl = run_graph_success
        session_mod = importlib.import_module("ge.session.session")

        session = session_mod.Session()
        self.assertEqual(session.run_graph(3, []), [])

    def test_offline_compile_failures_raise_ge_error(self):
        error_mod = importlib.import_module("ge.error")
        offline_mod = importlib.import_module("ge.offline_compile.offline_compile")
        model = offline_mod.ModelBuffer.__new__(offline_mod.ModelBuffer)
        model._handle = offline_mod.ModelBufferDataPtr()
        model._owns_handle = False

        cases = (
            (
                self.fake_lib.GeApiWrapper_OfflineCompile_BuildInitialize,
                lambda: offline_mod.build_initialize({}),
                "BuildInitialize",
            ),
            (
                self.fake_lib.GeApiWrapper_OfflineCompile_BuildModel,
                lambda: offline_mod.build_model(offline_mod.Graph()),
                "BuildModel",
            ),
            (
                self.fake_lib.GeApiWrapper_OfflineCompile_SaveModel,
                lambda: offline_mod.save_model("out", model),
                "SaveModel",
            ),
            (
                self.fake_lib.GeApiWrapper_OfflineCompile_BundleBuildModel,
                lambda: offline_mod.bundle_build_model([
                    offline_mod.GraphWithOptions(offline_mod.Graph()),
                    offline_mod.GraphWithOptions(offline_mod.Graph()),
                ]),
                "BundleBuildModel",
            ),
            (
                self.fake_lib.GeApiWrapper_OfflineCompile_BundleSaveModel,
                lambda: offline_mod.bundle_save_model("bundle", model),
                "BundleSaveModel",
            ),
        )

        for c_func, call, api_name in cases:
            with self.subTest(api_name=api_name):
                c_func.impl = lambda *_args: 145000
                with self.assertRaisesRegex(error_mod.GeError, f"{api_name}.*E10062"):
                    call()
                c_func.impl = lambda *_args: 0


if __name__ == "__main__":
    unittest.main()
