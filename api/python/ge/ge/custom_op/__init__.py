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

"""Public Python GE custom op API."""

from .base import BaseCustomOp, EagerExecuteOp, StatusLike
from .bootstrap import ENV_PY_CUSTOM_OP_PATH
from .bootstrap import load_custom_op_plugins
from .context import EagerOpExecutionContext
from .registry import CustomOpDescriptor
from .registry import clear_registered_custom_ops
from .registry import get_registered_custom_op_by_descriptor_key
from .registry import get_registered_custom_op_dicts
from .registry import get_registered_custom_ops
from .registry import register_custom_op

__all__ = [
    "BaseCustomOp",
    "CustomOpDescriptor",
    "EagerExecuteOp",
    "ENV_PY_CUSTOM_OP_PATH",
    "EagerOpExecutionContext",
    "StatusLike",
    "clear_registered_custom_ops",
    "get_registered_custom_op_by_descriptor_key",
    "get_registered_custom_op_dicts",
    "get_registered_custom_ops",
    "load_custom_op_plugins",
    "register_custom_op",
]
