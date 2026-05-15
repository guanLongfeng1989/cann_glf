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

"""Build Python pass native wheels for all supported Python versions found in PATH or Conda envs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


SUPPORTED_TAGS = ("cp39", "cp310", "cp311", "cp312", "cp313", "cp314")


def _repo_root() -> Path:
    for parent in Path(__file__).resolve().parents:
        if (parent / "api" / "python" / "ge").is_dir() and (parent / "CMakeLists.txt").is_file():
            return parent
    raise RuntimeError("Cannot locate repository root")


def _run(command: Sequence[str], cwd: Optional[Path] = None) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=os.fspath(cwd) if cwd is not None else None,
                          text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)


def _python_tag(python: str) -> Optional[Tuple[str, str]]:
    command = [
        python,
        "-c",
        "import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.executable)",
    ]
    completed = _run(command)
    if completed.returncode != 0:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    return lines[0], lines[1]


def _candidate_python_commands() -> Iterable[str]:
    for tag in SUPPORTED_TAGS:
        yield f"python{tag[2]}.{tag[3:]}"
    yield "python3"
    yield "python"


def _python_in_env(env_dir: Path) -> Path:
    return env_dir / "bin" / "python"


def _append_conda_python(candidates: List[str], env_dir: Path) -> None:
    python = _python_in_env(env_dir)
    if python.is_file():
        candidates.append(os.fspath(python))


def _conda_executable_candidates() -> Iterable[str]:
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        yield conda_exe
    yield "conda"


def _conda_envs_from_command() -> List[str]:
    for conda in _conda_executable_candidates():
        conda_path = shutil.which(conda)
        if conda_path is None:
            conda_file = Path(conda)
            if not conda_file.is_file():
                continue
            conda_path = os.fspath(conda_file)
        completed = _run([conda_path, "env", "list", "--json"])
        if completed.returncode != 0:
            continue
        try:
            envs = json.loads(completed.stdout).get("envs", [])
        except json.JSONDecodeError:
            continue
        return [env for env in envs if isinstance(env, str)]
    return []


def _add_conda_env_root(roots: List[Path], root: Path) -> None:
    if root.is_dir() and root not in roots:
        roots.append(root)


def _conda_env_roots() -> List[Path]:
    roots: List[Path] = []
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        prefix = Path(conda_prefix)
        if prefix.parent.name == "envs":
            _add_conda_env_root(roots, prefix.parent)
        else:
            _add_conda_env_root(roots, prefix / "envs")

    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        exe = Path(conda_exe)
        if len(exe.parents) >= 2:
            _add_conda_env_root(roots, exe.parents[1] / "envs")

    home = Path.home()
    for root in (home / "miniconda3" / "envs", home / "anaconda3" / "envs", home / ".conda" / "envs"):
        _add_conda_env_root(roots, root)
    return roots


def _conda_python_candidates() -> Iterable[str]:
    candidates: List[str] = []
    for env in _conda_envs_from_command():
        _append_conda_python(candidates, Path(env))
    for root in _conda_env_roots():
        for env_dir in sorted(root.iterdir()):
            if env_dir.is_dir():
                _append_conda_python(candidates, env_dir)
    return candidates


def _discover_pythons(explicit_pythons: Sequence[str], requested_tags: Sequence[str]) -> Dict[str, str]:
    requested = set(requested_tags or SUPPORTED_TAGS)
    discovered: Dict[str, str] = {}
    seen = set()
    for python in [*explicit_pythons, *_candidate_python_commands(), *_conda_python_candidates()]:
        python_path = shutil.which(python)
        if python_path is None:
            candidate_path = Path(python)
            if not candidate_path.is_file():
                continue
            python_path = os.fspath(candidate_path)
        real_path = os.path.realpath(python_path)
        if real_path in seen:
            continue
        seen.add(real_path)
        tag_and_executable = _python_tag(python_path)
        if tag_and_executable is None:
            continue
        tag, executable = tag_and_executable
        if tag in requested and tag in SUPPORTED_TAGS and tag not in discovered:
            discovered[tag] = executable
    return discovered


def _configure_build(args: argparse.Namespace, tag: str, python: str, build_dir: Path) -> None:
    command: List[str] = ["cmake", "-S", os.fspath(args.source_dir), "-B", os.fspath(build_dir)]
    if args.generator:
        command.extend(["-G", args.generator])
    command.append(f"-DHI_PYTHON={python}")
    if args.cmake_prefix_path:
        command.append(f"-DCMAKE_PREFIX_PATH={';'.join(args.cmake_prefix_path)}")
    command.extend(args.cmake_arg)
    completed = _run(command)
    if completed.returncode != 0:
        raise RuntimeError(f"Configure failed for {tag} with {python}:\n{completed.stdout}")


def _build_native_wheel(tag: str, build_dir: Path, target: str, jobs: int) -> None:
    command = ["cmake", "--build", os.fspath(build_dir), "--target", target, "--", f"-j{jobs}"]
    completed = _run(command)
    if completed.returncode != 0:
        raise RuntimeError(f"Build failed for {tag}:\n{completed.stdout}")


def _collect_wheels(tag: str, build_dir: Path, dist_dir: Path) -> List[Path]:
    wheel_dir = build_dir / "api" / "python" / "ge"
    wheels = sorted(wheel_dir.glob(f"ge_py_pass_bridge-*-{tag}-{tag}-*.whl"))
    if not wheels:
        raise RuntimeError(f"No native wheel generated for {tag} under {wheel_dir}")
    dist_dir.mkdir(parents=True, exist_ok=True)
    copied: List[Path] = []
    for wheel in wheels:
        target = dist_dir / wheel.name
        shutil.copy2(wheel, target)
        copied.append(target)
    return copied


def _build_one(args: argparse.Namespace, tag: str, python: str) -> List[Path]:
    build_dir = args.build_root / tag
    if args.fresh and build_dir.exists():
        shutil.rmtree(build_dir)
    if args.dry_run:
        print(f"{tag}: {python} -> {build_dir}")
        return []
    _configure_build(args, tag, python, build_dir)
    _build_native_wheel(tag, build_dir, args.target, args.jobs)
    return _collect_wheels(tag, build_dir, args.dist_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=_repo_root())
    parser.add_argument("--build-root", type=Path, default=_repo_root() / "build_python_pass_native_matrix")
    parser.add_argument("--dist-dir", type=Path, default=None)
    parser.add_argument("--python", action="append", default=[],
                        help="Optional Python executable to include before PATH and Conda probing.")
    parser.add_argument("--tag", action="append", choices=SUPPORTED_TAGS, default=[],
                        help="Optional supported Python tag filter.")
    parser.add_argument("--cmake-arg", action="append", default=[],
                        help="Extra -D arguments passed to each CMake configure, for example --cmake-arg=-DKEY=VALUE.")
    parser.add_argument("--cmake-prefix-path", action="append", default=[],
                        help="One CMAKE_PREFIX_PATH entry passed to each CMake configure.")
    parser.add_argument("--generator", default="")
    parser.add_argument("--target", default="ge_python_native_wheel",
                        help="CMake build target used in each per-Python build directory.")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.source_dir = args.source_dir.resolve()
    args.build_root = args.build_root.resolve()
    args.dist_dir = (args.dist_dir or (args.build_root / "dist")).resolve()
    return args


def main() -> None:
    args = parse_args()
    pythons = _discover_pythons(args.python, args.tag)
    if not pythons:
        raise RuntimeError("No supported Python interpreter found for native wheel matrix")
    built_wheels: List[Path] = []
    for tag in SUPPORTED_TAGS:
        python = pythons.get(tag)
        if python is None:
            continue
        built_wheels.extend(_build_one(args, tag, python))
    for wheel in built_wheels:
        print(os.fspath(wheel))


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(err, file=sys.stderr)
        sys.exit(1)
