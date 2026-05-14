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

"""Load and re-export the selected Python pass native module."""

from __future__ import annotations

from ._artifact_utils import current_platform_tag
from ._artifact_utils import current_python_tag
from ._artifact_utils import find_prebuilt_artifact
from ._artifact_utils import load_native_module
from ._artifact_codegen import ensure_artifact


_artifact = find_prebuilt_artifact()
if _artifact is None:
    try:
        _artifact = ensure_artifact()
    except Exception as err:
        raise ImportError(
            "No matching ge python pass native artifact for "
            f"{current_python_tag()}-{current_platform_tag()}; "
            "runtime fallback requires CANN run package libraries and pybind11 "
            "installed in the current Python environment"
        ) from err

_native = load_native_module(_artifact.native_path)

MatchResult = _native.MatchResult
PassContext = _native.PassContext
Pattern = _native.Pattern
PatternMatcherConfig = _native.PatternMatcherConfig
PatternMatcherConfigBuilder = _native.PatternMatcherConfigBuilder
SubgraphInput = _native.SubgraphInput
SubgraphOutput = _native.SubgraphOutput
SubgraphBoundary = _native.SubgraphBoundary
SubgraphRewriter = _native.SubgraphRewriter
borrow_match_result = _native.borrow_match_result
borrow_node = _native.borrow_node
clone_pattern_matcher_config = _native.clone_pattern_matcher_config
release_graph = _native.release_graph

__all__ = [
    "MatchResult",
    "PassContext",
    "Pattern",
    "PatternMatcherConfig",
    "PatternMatcherConfigBuilder",
    "SubgraphInput",
    "SubgraphOutput",
    "SubgraphBoundary",
    "SubgraphRewriter",
    "borrow_match_result",
    "borrow_node",
    "clone_pattern_matcher_config",
    "release_graph",
]
