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

"""Bridge-facing Python runtime helpers for GE custom ops."""

import sys
import threading
from dataclasses import dataclass
from typing import Dict

from .base import BaseCustomOp, EagerExecuteOp, StatusLike
from .bootstrap import get_registered_custom_ops, load_custom_op_plugins
from .registry import get_registered_custom_op_by_descriptor_key


@dataclass
class _CustomOpHolder:
    descriptor_key: str
    instance_id: str
    instance: BaseCustomOp


_HOLDER_LOCK = threading.RLock()
_CUSTOM_OP_HOLDERS: Dict[str, _CustomOpHolder] = {}


def load_and_get_custom_op_descriptors() -> list:
    load_custom_op_plugins()
    return get_registered_custom_ops()


def _get_holder(instance_id: str) -> _CustomOpHolder:
    with _HOLDER_LOCK:
        holder = _CUSTOM_OP_HOLDERS.get(instance_id)
    if holder is None:
        raise KeyError(f"python custom op holder is not created: {instance_id}")
    return holder


def _get_eager_execute_op(instance_id: str) -> EagerExecuteOp:
    instance = _get_holder(instance_id).instance
    if not isinstance(instance, EagerExecuteOp):
        raise TypeError(
            f"python custom op does not implement EagerExecuteOp: {instance_id}"
        )
    return instance


def _get_or_load_descriptor(descriptor_key: str):
    descriptor = get_registered_custom_op_by_descriptor_key(descriptor_key)
    if descriptor is not None:
        return descriptor
    load_custom_op_plugins()
    descriptor = get_registered_custom_op_by_descriptor_key(descriptor_key)
    if descriptor is None:
        raise KeyError(f"python custom op descriptor_key not found: {descriptor_key}")
    return descriptor


def create_custom_op_holder(instance_id: str, descriptor_key: str) -> bool:
    descriptor = _get_or_load_descriptor(descriptor_key)
    with _HOLDER_LOCK:
        if instance_id in _CUSTOM_OP_HOLDERS:
            return True
        _CUSTOM_OP_HOLDERS[instance_id] = _CustomOpHolder(
            descriptor_key=descriptor_key,
            instance_id=instance_id,
            instance=descriptor.cls(),
        )
    return True


def destroy_custom_op_holder(instance_id: str) -> bool:
    with _HOLDER_LOCK:
        return _CUSTOM_OP_HOLDERS.pop(instance_id, None) is not None


def call_execute(instance_id: str, ctx) -> StatusLike:
    try:
        custom_op = _get_eager_execute_op(instance_id)
        return custom_op.execute(ctx)
    finally:
        ctx._invalidate()


def clear_custom_op_holders() -> None:
    with _HOLDER_LOCK:
        _CUSTOM_OP_HOLDERS.clear()


def clear_loaded_custom_op_modules() -> None:
    """Clear all dynamically loaded custom op modules from sys.modules to avoid test pollution."""
    keys_to_remove = [key for key in sys.modules if key.startswith("_ge_py_custom_op_")]
    for key in keys_to_remove:
        del sys.modules[key]
