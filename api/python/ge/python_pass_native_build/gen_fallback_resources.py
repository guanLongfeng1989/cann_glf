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

"""Generate runtime fallback resources for GE Python pass."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Iterable, List


def _copy_files(files: Iterable[Path], output_dir: Path, subdir: str) -> List[str]:
    rel_paths: List[str] = []
    target_dir = output_dir / subdir
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in files:
        src_path = src.resolve()
        dst = target_dir / src_path.name
        shutil.copy2(src_path, dst)
        rel_paths.append(dst.relative_to(output_dir).as_posix())
    return rel_paths


def _compute_sources_hash(src_dir: Path, include_dir: Path) -> str:
    hasher = hashlib.sha256()
    paths = sorted(
        list(src_dir.rglob("*")) + list(include_dir.rglob("*")),
        key=lambda item: item.relative_to(src_dir.parent).as_posix(),
    )
    for path in paths:
        if not path.is_file():
            continue
        rel_path = path.relative_to(src_dir.parent).as_posix()
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(path.read_bytes())
        hasher.update(b"\0")
    return f"sha256:{hasher.hexdigest()}"


def _build_config(bridge_abi: int, sources_hash: str) -> dict:
    return {
        "bridge_abi": bridge_abi,
        "sources_hash": sources_hash,
        "targets": {
            "bridge": {
                "output": "libge_python_pass_bridge.so",
                "include_dirs": [
                    "include/bridge",
                    "@CANN_INCLUDE_DIR@",
                    "@CANN_PKG_INC@",
                    "@CANN_PKG_INC@/base",
                    "@CANN_INCLUDE_DIR@/external",
                    "@CANN_INCLUDE_DIR@/air",
                    "@CANN_INCLUDE_DIR@/air/external",
                    "@CANN_INCLUDE_DIR@/air/graph_metadef",
                    "@CANN_INCLUDE_DIR@/air/graph_metadef/external",
                    "@CANN_INCLUDE_DIR@/metadef",
                    "@CANN_INCLUDE_DIR@/metadef/external",
                    "@PYTHON_INCLUDE@",
                    "@PYBIND11_INCLUDE@",
                ],
                "defines": [
                    "LINUX=0",
                    "PROTOBUF_INLINE_NOT_IN_HEADERS=0",
                    "SUPPORT_LARGE_MODEL_ENABLE=1",
                    "_GLIBCXX_USE_CXX11_ABI=0",
                    "google=ascend_private",
                ],
                "compile_options": [
                    "-fPIC",
                    "-O2",
                    "-std=c++17",
                ],
                "library_dirs": [
                    "@CANN_LIB64@",
                ],
                "link_libraries": [
                    "-lregister",
                    "-lgraph",
                    "-lge_common",
                    "-lunified_dlog",
                    "@PYTHON_LIBRARY@",
                ],
                "link_options": [],
            },
            "native": {
                "output": "_ge_pass_native.so",
                "include_dirs": [
                    "include/native",
                    "@CANN_INCLUDE_DIR@",
                    "@CANN_PKG_INC@",
                    "@CANN_PKG_INC@/base",
                    "@CANN_INCLUDE_DIR@/external",
                    "@CANN_INCLUDE_DIR@/air",
                    "@CANN_INCLUDE_DIR@/air/external",
                    "@CANN_INCLUDE_DIR@/air/graph_metadef",
                    "@CANN_INCLUDE_DIR@/air/graph_metadef/external",
                    "@CANN_INCLUDE_DIR@/metadef",
                    "@CANN_INCLUDE_DIR@/metadef/external",
                    "@PYTHON_INCLUDE@",
                    "@PYBIND11_INCLUDE@",
                ],
                "defines": [
                    "LINUX=0",
                    "PYBIND11_NO_ASSERT_GIL_HELD_INCREF_DECREF",
                    "SUPPORT_LARGE_MODEL_ENABLE=1",
                    "_GLIBCXX_USE_CXX11_ABI=0",
                ],
                "compile_options": [
                    "-fPIC",
                    "-O2",
                    "-std=c++17",
                ],
                "library_dirs": [
                    "@CANN_LIB64@",
                ],
                "link_libraries": [
                    "-lgraph",
                    "-lge_compiler",
                    "-lregister",
                    "-lge_common",
                    "-lunified_dlog",
                ],
                "link_options": ["-s"],
            },
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bridge-abi", type=int, required=True)
    parser.add_argument("--bridge-source", type=Path, nargs="+", required=True)
    parser.add_argument("--bridge-header", type=Path, nargs="+", required=True)
    parser.add_argument("--native-source", type=Path, nargs="+", required=True)
    parser.add_argument("--native-header", type=Path, nargs="+", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    _copy_files(args.bridge_source, output_dir, "src/bridge")
    _copy_files(args.bridge_header, output_dir, "include/bridge")
    _copy_files(args.native_source, output_dir, "src/native")
    _copy_files(args.native_header, output_dir, "include/native")

    sources_hash = _compute_sources_hash(output_dir / "src", output_dir / "include")
    config = _build_config(args.bridge_abi, sources_hash)
    config_bytes = json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    (output_dir / "build_config.json").write_bytes(config_bytes)


if __name__ == "__main__":
    main()
