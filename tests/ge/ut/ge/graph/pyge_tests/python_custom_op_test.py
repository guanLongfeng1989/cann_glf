#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pytest coverage for Python custom op API and bridge descriptor protocol."""

import importlib
import textwrap
from pathlib import Path

import pytest

try:
    bootstrap = importlib.import_module("ge.custom_op.bootstrap")
    bridge = importlib.import_module("ge.custom_op._bridge")
    custom_op = importlib.import_module("ge.custom_op")
except ImportError as exc:
    pytest.skip(f"无法导入 Python custom op 相关模块: {exc}", allow_module_level=True)


@pytest.fixture(autouse=True)
def clear_python_custom_op_runtime(monkeypatch):
    monkeypatch.delenv(bootstrap.ENV_PY_CUSTOM_OP_PATH, raising=False)
    custom_op.clear_registered_custom_ops()
    bridge.clear_custom_op_holders()
    bridge.clear_loaded_custom_op_modules()
    yield
    bridge.clear_custom_op_holders()
    bridge.clear_loaded_custom_op_modules()
    custom_op.clear_registered_custom_ops()


def _write_custom_op_module(
    dir_path: Path, module_name: str, class_name: str, op_type: str
) -> Path:
    file_path = dir_path / f"{module_name}.py"
    file_path.write_text(
        textwrap.dedent(f"""
        from ge.custom_op import EagerExecuteOp, register_custom_op

        @register_custom_op(op_type="{op_type}")
        class {class_name}(EagerExecuteOp):
            def execute(self, ctx):
                return True
    """).strip()
        + "\n",
        encoding="utf-8",
    )
    return file_path


def test_register_custom_op_exports_descriptor_dict():
    @custom_op.register_custom_op(op_type="AddCustom")
    class AddCustom(custom_op.EagerExecuteOp):
        def execute(self, ctx):
            return True

    descriptors = custom_op.get_registered_custom_op_dicts()

    assert len(descriptors) == 1
    assert descriptors[0]["kind"] == "custom_op"
    assert descriptors[0]["op_type"] == "AddCustom"
    assert descriptors[0]["class_name"] == "AddCustom"
    assert descriptors[0]["interfaces"] == ["eager_execute"]
    assert AddCustom.__ge_custom_op_descriptor__.to_bridge_dict() == descriptors[0]


def test_register_custom_op_rejects_duplicate_op_type():
    @custom_op.register_custom_op(op_type="AddCustom")
    class AddCustom(custom_op.EagerExecuteOp):
        def execute(self, ctx):
            return True

    with pytest.raises(ValueError, match="custom op type already exists"):

        @custom_op.register_custom_op(op_type="AddCustom")
        class AddCustomAgain(custom_op.EagerExecuteOp):
            def execute(self, ctx):
                return True


def test_register_custom_op_rejects_invalid_op_type():
    with pytest.raises(TypeError, match="non-empty string"):
        custom_op.register_custom_op(op_type="")

    with pytest.raises(TypeError, match="non-empty string"):
        custom_op.register_custom_op(op_type=None)


def test_register_custom_op_rejects_non_custom_op_class():
    with pytest.raises(TypeError, match="expects a BaseCustomOp subclass"):

        @custom_op.register_custom_op(op_type="BadCustom")
        class BadCustom:
            pass


def test_register_custom_op_rejects_unsupported_base_only_class():
    with pytest.raises(TypeError, match="expects a supported BaseCustomOp subclass"):

        @custom_op.register_custom_op(op_type="BaseOnlyCustom")
        class BaseOnlyCustom(custom_op.BaseCustomOp):
            pass


def test_bridge_custom_op_holder_and_execute():
    @custom_op.register_custom_op(op_type="AddCustom")
    class AddCustom(custom_op.EagerExecuteOp):
        def __init__(self):
            self.called_ctx = None

        def execute(self, ctx):
            self.called_ctx = ctx
            return ctx == "fake_ctx"

    descriptors = bridge.load_and_get_custom_op_descriptors()
    assert len(descriptors) == 1

    instance_id = "AddCustom#1"
    descriptor_key = descriptors[0]["descriptor_key"]
    assert bridge.create_custom_op_holder(instance_id, descriptor_key) is True
    assert bridge.call_execute(instance_id, "fake_ctx") is True
    assert bridge.destroy_custom_op_holder(instance_id) is True


@pytest.mark.parametrize("execute_result", [None, True, False, 123])
def test_bridge_call_execute_returns_status_like(execute_result):
    @custom_op.register_custom_op(op_type="StatusLikeCustom")
    class StatusLikeCustom(custom_op.EagerExecuteOp):
        def execute(self, ctx):
            return execute_result

    descriptor_key = bridge.load_and_get_custom_op_descriptors()[0]["descriptor_key"]
    instance_id = "StatusLikeCustom#1"
    assert bridge.create_custom_op_holder(instance_id, descriptor_key) is True
    assert bridge.call_execute(instance_id, "fake_ctx") == execute_result
    assert bridge.destroy_custom_op_holder(instance_id) is True


def test_bridge_rejects_unknown_descriptor_key():
    with pytest.raises(KeyError, match="descriptor_key not found"):
        bridge.create_custom_op_holder("unknown#1", "not-found")


def test_bridge_loads_custom_op_plugins_from_env_path(tmp_path, monkeypatch):
    module_path = _write_custom_op_module(
        tmp_path, "env_custom_op", "EnvCustomOp", "EnvCustom"
    )
    monkeypatch.setenv(bootstrap.ENV_PY_CUSTOM_OP_PATH, str(module_path))

    descriptors = bridge.load_and_get_custom_op_descriptors()

    assert len(descriptors) == 1
    assert descriptors[0]["op_type"] == "EnvCustom"
    assert descriptors[0]["class_name"] == "EnvCustomOp"
    assert descriptors[0]["interfaces"] == ["eager_execute"]


def test_load_custom_op_plugins_rejects_missing_path(monkeypatch):
    monkeypatch.setenv(bootstrap.ENV_PY_CUSTOM_OP_PATH, "/path/not/exist/custom_op.py")

    with pytest.raises(FileNotFoundError, match="python custom op path does not exist"):
        bridge.load_and_get_custom_op_descriptors()
