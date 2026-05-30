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

"""Pytest coverage for Python pass fallback artifact discovery."""

import importlib.util
import json
import sys
import types
import uuid
from pathlib import Path

import pytest


def _find_repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "api/python/ge/ge/passes/_artifact_utils.py").is_file():
            return parent
    pytest.skip("Cannot find GE repository root.", allow_module_level=True)


def _load_module(module_name: str, module_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        pytest.skip(f"Cannot load module spec for {module_path}.", allow_module_level=True)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_fallback_modules():
    passes_dir = _find_repo_root() / "api/python/ge/ge/passes"
    package_name = f"_ge_pass_fallback_test_{uuid.uuid4().hex}"
    package = types.ModuleType(package_name)
    package.__path__ = [str(passes_dir)]
    sys.modules[package_name] = package
    artifact_module = _load_module(f"{package_name}._artifact_utils", passes_dir / "_artifact_utils.py")
    runtime_module = _load_module(f"{package_name}.runtime", passes_dir / "runtime.py")
    return artifact_module, runtime_module


artifact_utils, runtime = _load_fallback_modules()


def _write_codegen_config(codegen_dir: Path, content: str = "{}") -> None:
    codegen_dir.mkdir(parents=True, exist_ok=True)
    (codegen_dir / "build_config.json").write_text(content, encoding="utf-8")


def _write_cached_artifact(artifact_dir: Path, python_tag: str, platform_tag: str, bridge_abi: int) -> None:
    artifact_dir.mkdir(parents=True)
    (artifact_dir / "libge_python_pass_bridge.so").touch()
    (artifact_dir / "_ge_pass_native.so").touch()
    manifest = {
        "python_tag": python_tag,
        "platform": platform_tag,
        "bridge_abi": bridge_abi,
        "artifacts": {
            "bridge": "libge_python_pass_bridge.so",
            "native": "_ge_pass_native.so",
        },
    }
    (artifact_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_find_cached_artifact_from_configured_cache(tmp_path, monkeypatch):
    codegen_dir = tmp_path / "codegen"
    _write_codegen_config(codegen_dir)
    monkeypatch.setenv("GE_PY_PASS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(artifact_utils, "codegen_root", lambda: codegen_dir)

    artifact_dir = artifact_utils.cache_artifact_dir()
    assert artifact_dir is not None
    _write_cached_artifact(
        artifact_dir,
        artifact_utils.current_python_tag(),
        artifact_utils.current_platform_tag(),
        artifact_utils.BRIDGE_ABI_VERSION,
    )

    artifact = artifact_utils.find_cached_artifact()

    assert artifact is not None
    assert artifact.bridge_path == artifact_dir / "libge_python_pass_bridge.so"
    assert artifact.native_path == artifact_dir / "_ge_pass_native.so"


def test_find_cached_artifact_rejects_runtime_mismatch(tmp_path, monkeypatch):
    codegen_dir = tmp_path / "codegen"
    _write_codegen_config(codegen_dir)
    monkeypatch.setenv("GE_PY_PASS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(artifact_utils, "codegen_root", lambda: codegen_dir)

    artifact_dir = artifact_utils.cache_artifact_dir()
    assert artifact_dir is not None
    _write_cached_artifact(
        artifact_dir,
        "cp000",
        artifact_utils.current_platform_tag(),
        artifact_utils.BRIDGE_ABI_VERSION,
    )

    assert artifact_utils.find_cached_artifact() is None


def test_find_cached_artifact_rejects_missing_bridge(tmp_path, monkeypatch):
    codegen_dir = tmp_path / "codegen"
    _write_codegen_config(codegen_dir)
    monkeypatch.setenv("GE_PY_PASS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(artifact_utils, "codegen_root", lambda: codegen_dir)

    artifact_dir = artifact_utils.cache_artifact_dir()
    assert artifact_dir is not None
    _write_cached_artifact(
        artifact_dir,
        artifact_utils.current_python_tag(),
        artifact_utils.current_platform_tag(),
        artifact_utils.BRIDGE_ABI_VERSION,
    )
    (artifact_dir / "libge_python_pass_bridge.so").unlink()

    assert artifact_utils.find_cached_artifact() is None


def test_resolve_build_inputs_rejects_modified_codegen_sources(tmp_path, monkeypatch):
    codegen_dir = tmp_path / "codegen"
    source_dir = codegen_dir / "src" / "bridge"
    include_dir = codegen_dir / "include" / "bridge"
    source_dir.mkdir(parents=True)
    include_dir.mkdir(parents=True)
    source_path = source_dir / "bridge.cc"
    source_path.write_text("int x = 0;\n", encoding="utf-8")
    (include_dir / "bridge.h").write_text("#pragma once\n", encoding="utf-8")
    sources_hash = runtime._compute_sources_hash(codegen_dir / "src", codegen_dir / "include")
    _write_codegen_config(codegen_dir, json.dumps({"sources_hash": sources_hash}))
    monkeypatch.setattr(runtime, "codegen_root", lambda: codegen_dir)

    assert runtime._resolve_build_inputs() is not None

    source_path.write_text("int x = 1;\n", encoding="utf-8")
    assert runtime._resolve_build_inputs() is None
