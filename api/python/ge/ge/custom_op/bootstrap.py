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

"""Discovery and loading utilities for Python GE custom op plugins."""

import importlib
import importlib.util
import os
import sys
from pathlib import Path
from types import ModuleType
from typing import Iterable, List

from .registry import get_registered_custom_op_dicts

ENV_PY_CUSTOM_OP_PATH = "ASCEND_CUSTOM_OPP_PATH"
_MODULE_PREFIX = "_ge_py_custom_op_"


def _normalize_path_list(path_value: str) -> List[str]:
    if not path_value:
        return []
    return [item.strip() for item in path_value.split(os.pathsep) if item.strip()]


def _load_module_from_file(file_path: Path) -> ModuleType:
    module_name = f"{_MODULE_PREFIX}{file_path.stem}_{abs(hash(str(file_path)))}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load python custom op file: {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _scan_modules_from_path(path_item: str) -> List[ModuleType]:
    path = Path(path_item)
    if not path.exists():
        raise FileNotFoundError(f"python custom op path does not exist: {path}")
    if path.is_file():
        if path.suffix != ".py":
            raise ValueError(f"python custom op file must end with .py: {path}")
        return [_load_module_from_file(path)]

    modules: List[ModuleType] = []
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    for child in sorted(path.iterdir(), key=lambda item: item.name):
        if child.name.startswith("_"):
            continue
        if child.is_file() and child.suffix == ".py":
            modules.append(_load_module_from_file(child))
            continue
        if child.is_dir() and (child / "__init__.py").exists():
            modules.append(importlib.import_module(child.name))
    return modules


def load_custom_op_plugins() -> List[ModuleType]:
    """Load custom op plugins from the env-configured path list."""

    loaded_modules: List[ModuleType] = []
    seen_module_names = set()

    def append_modules(modules: Iterable[ModuleType]) -> None:
        for module in modules:
            module_name = getattr(module, "__name__", "")
            if module_name in seen_module_names:
                continue
            seen_module_names.add(module_name)
            loaded_modules.append(module)

    env_paths = _normalize_path_list(os.getenv(ENV_PY_CUSTOM_OP_PATH, ""))
    for path_item in env_paths:
        append_modules(_scan_modules_from_path(path_item))
    return loaded_modules


def get_registered_custom_ops() -> List[dict]:
    return get_registered_custom_op_dicts()
