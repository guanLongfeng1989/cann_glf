#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import argparse
import csv
import os
import time
from dataclasses import dataclass

import numpy as np

from ge.es.graph_builder import GraphBuilder
from ge.graph import DumpFormat, Tensor
from ge.graph.types import DataType, Format
from ge.ge_global import GeApi
from ge.session import Session
from ge.es.all import AddN, Div, MatMulV2


@dataclass(frozen=True)
class ShapeConfig:
    m: int
    k: int
    n: int


DEFAULT_SHAPE = ShapeConfig(100, 1033, 6)
DEFAULT_BENCH_MATMUL_COUNT = 100
DEFAULT_SWEEP_SHAPES = [
    ShapeConfig(100, 1033, 2),
    ShapeConfig(100, 1033, 4),
    ShapeConfig(100, 1033, 6),
    ShapeConfig(100, 1033, 7),
    ShapeConfig(100, 1033, 15),
    ShapeConfig(100, 1033, 31),
    ShapeConfig(100, 2048, 6),
    ShapeConfig(100, 4096, 6),
    ShapeConfig(256, 1033, 6),
    ShapeConfig(512, 1033, 6),
    ShapeConfig(256, 2048, 15),
    ShapeConfig(512, 2048, 15),
]
SWEEP_PRESET_NAMES = ["default", "n_sweep", "k_sweep"]


def make_input_data(shape):
    data = np.empty((shape.m, shape.k), dtype=np.float32)
    for index in range(data.size):
        data.flat[index] = ((index % 97) - 48) * 0.005
    return data


def make_right_weight_data(shape):
    data = np.empty((shape.k, shape.n), dtype=np.float32)
    for row in range(shape.k):
        for col in range(shape.n):
            data[row, col] = (((row * 31 + col * 17) % 101) - 50) * 0.001
    return data


def build_one_matmul_v2(builder, input_holder, shape, after_pass):
    weight_data = make_right_weight_data(shape)
    if after_pass:
        weight = builder.create_const_float(weight_data.T.flatten().tolist(), shape=[shape.n, shape.k])
        return MatMulV2(input_holder, weight, None, None, transpose_x1=False, transpose_x2=True)

    weight = builder.create_const_float(weight_data.flatten().tolist(), shape=[shape.k, shape.n])
    return MatMulV2(input_holder, weight, None, None, transpose_x1=False, transpose_x2=False)


def build_matmul_transpose_const_graph(shape, after_pass=False, matmul_count=1):
    graph_kind = "AfterPass" if after_pass else "BeforePass"
    graph_name = f"MatmulTransposeConst{graph_kind}M{shape.m}K{shape.k}N{shape.n}Py"
    builder = GraphBuilder(graph_name)
    input_holder = builder.create_input(
        index=0,
        name="input",
        data_type=DataType.DT_FLOAT,
        shape=[shape.m, shape.k]
    )

    if matmul_count <= 1:
        result = build_one_matmul_v2(builder, input_holder, shape, after_pass)
        builder.set_graph_output(result, 0)
        return builder.build_and_reset()

    matmul_results = [
        build_one_matmul_v2(builder, input_holder, shape, after_pass)
        for _ in range(matmul_count)
    ]
    result = Div(AddN(matmul_results, N=matmul_count), builder.create_scalar_float(float(matmul_count)))
    builder.set_graph_output(result, 0)
    return builder.build_and_reset()


def make_dump_suffix(kind, shape):
    suffix = f"matmul_transpose_const_{kind}_pass_py"
    if shape == DEFAULT_SHAPE:
        return suffix
    return f"{suffix}_m{shape.m}_k{shape.k}_n{shape.n}"


def dump_graphs(shape):
    before_suffix = make_dump_suffix("before", shape)
    after_suffix = make_dump_suffix("after", shape)

    before_graph = build_matmul_transpose_const_graph(shape, after_pass=False)
    before_graph.dump_to_file(format=DumpFormat.kOnnx, suffix=before_suffix)
    before_graph.dump_to_file(format=DumpFormat.kTxt, suffix=before_suffix)

    after_graph = build_matmul_transpose_const_graph(shape, after_pass=True)
    after_graph.dump_to_file(format=DumpFormat.kOnnx, suffix=after_suffix)
    after_graph.dump_to_file(format=DumpFormat.kTxt, suffix=after_suffix)

    compare_name = "matmul_transpose_const_graph_compare_py.txt"
    if shape != DEFAULT_SHAPE:
        compare_name = f"matmul_transpose_const_graph_compare_m{shape.m}_k{shape.k}_n{shape.n}_py.txt"
    with open(compare_name, "w", encoding="utf-8") as compare_file:
        compare_file.write(
            "before pass:\n"
            f"  input: Data, shape [{shape.m}, {shape.k}], dtype float32\n"
            f"  right: Const, shape [{shape.k}, {shape.n}], dtype float32\n"
            "  matmul: MatMulV2, transpose_x1=false, transpose_x2=false\n"
            f"  output: [{shape.m}, {shape.n}]\n\n"
            "after pass:\n"
            f"  input: Data, shape [{shape.m}, {shape.k}], dtype float32\n"
            f"  right: Const, shape [{shape.n}, {shape.k}], dtype float32, data is transposed on host\n"
            "  matmul: MatMulV2, transpose_x1=false, transpose_x2=true\n"
            f"  output: [{shape.m}, {shape.n}]\n"
        )


def make_input_tensor(shape):
    input_data = make_input_data(shape)
    return Tensor(
        input_data.flatten().tolist(),
        None,
        DataType.DT_FLOAT,
        Format.FORMAT_ND,
        [shape.m, shape.k]
    )


def run_graph(session, graph_id, inputs):
    outputs = session.run_graph(graph_id, inputs)
    if outputs is None or len(outputs) == 0:
        raise RuntimeError(f"RunGraph success but outputs is empty, graph id: {graph_id}")
    return outputs


def warmup_graph(session, graph_id, inputs, warmup_count):
    for _ in range(warmup_count):
        run_graph(session, graph_id, inputs)


def timed_run_graph(session, graph_id, inputs):
    start = time.perf_counter()
    outputs = run_graph(session, graph_id, inputs)
    end = time.perf_counter()
    return (end - start) * 1000.0, outputs


def measure_graphs_alternately(session, before_graph_id, after_graph_id, inputs, repeat_count):
    before_total_ms = 0.0
    after_total_ms = 0.0
    before_outputs = None
    after_outputs = None
    for index in range(repeat_count):
        if index % 2 == 0:
            before_ms, before_outputs = timed_run_graph(session, before_graph_id, inputs)
            after_ms, after_outputs = timed_run_graph(session, after_graph_id, inputs)
        else:
            after_ms, after_outputs = timed_run_graph(session, after_graph_id, inputs)
            before_ms, before_outputs = timed_run_graph(session, before_graph_id, inputs)
        before_total_ms += before_ms
        after_total_ms += after_ms
    return before_total_ms, after_total_ms, before_outputs, after_outputs


def calc_diff_stats(before_outputs, after_outputs):
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    for before_tensor, after_tensor in zip(before_outputs, after_outputs):
        before_data = np.array(before_tensor.data, dtype=np.float32)
        after_data = np.array(after_tensor.data, dtype=np.float32)
        count = min(before_data.size, after_data.size)
        if count == 0:
            continue
        diff = np.abs(before_data[:count] - after_data[:count])
        rel = diff / np.maximum(np.abs(before_data[:count]), 1.0e-12)
        max_abs_diff = max(max_abs_diff, float(np.max(diff)))
        max_rel_diff = max(max_rel_diff, float(np.max(rel)))
    return max_abs_diff, max_rel_diff


def remove_graph_safely(session, graph_id):
    try:
        session.remove_graph(graph_id)
    except Exception as err:
        print(f"[Warning] remove graph {graph_id} failed: {err}")


def benchmark_one_shape(session, shape, graph_id_base, repeat_count, warmup_count, matmul_count, print_detail=True):
    before_graph_id = graph_id_base
    after_graph_id = graph_id_base + 1
    before_added = False
    after_added = False
    try:
        before_graph = build_matmul_transpose_const_graph(shape, after_pass=False, matmul_count=matmul_count)
        after_graph = build_matmul_transpose_const_graph(shape, after_pass=True, matmul_count=matmul_count)
        ret = session.add_graph(before_graph_id, before_graph)
        if ret != 0:
            raise RuntimeError(f"Add before graph failed, ret: {ret}")
        before_added = True
        ret = session.add_graph(after_graph_id, after_graph)
        if ret != 0:
            raise RuntimeError(f"Add after graph failed, ret: {ret}")
        after_added = True

        inputs = [make_input_tensor(shape)]
        warmup_graph(session, before_graph_id, inputs, warmup_count)
        warmup_graph(session, after_graph_id, inputs, warmup_count)

        before_total_ms, after_total_ms, before_outputs, after_outputs = measure_graphs_alternately(
            session, before_graph_id, after_graph_id, inputs, repeat_count
        )
        before_avg_ms = before_total_ms / repeat_count
        after_avg_ms = after_total_ms / repeat_count
        speedup = before_avg_ms / after_avg_ms
        improvement = (before_avg_ms - after_avg_ms) / before_avg_ms * 100.0
        max_abs_diff, max_rel_diff = calc_diff_stats(before_outputs, after_outputs)

        result = {
            "m": shape.m,
            "k": shape.k,
            "n": shape.n,
            "matmul_count": matmul_count,
            "repeat": repeat_count,
            "warmup": warmup_count,
            "before_avg_ms": before_avg_ms,
            "after_avg_ms": after_avg_ms,
            "before_total_ms": before_total_ms,
            "after_total_ms": after_total_ms,
            "speedup": speedup,
            "improvement_percent": improvement,
            "max_abs_diff": max_abs_diff,
            "max_rel_diff": max_rel_diff,
        }

        if print_detail:
            print(f"Shape: input [{shape.m}, {shape.k}], right const before [{shape.k}, {shape.n}], "
                  f"right const after [{shape.n}, {shape.k}]")
            print(f"Benchmark graph matmul count: {matmul_count}")
            print("Measure order: alternating before/after each repeat")
            print(f"Warmup count: {warmup_count}, repeat count: {repeat_count}")
            print(f"Before pass avg: {before_avg_ms:.6f} ms, total: {before_total_ms:.6f} ms")
            print(f"After pass avg:  {after_avg_ms:.6f} ms, total: {after_total_ms:.6f} ms")
            print(f"Speedup: {speedup:.6f}x, improvement: {improvement:.6f}%")
            print(f"Max abs diff: {max_abs_diff:.6f}, max rel diff: {max_rel_diff:.6f}")
        return result
    finally:
        if after_added:
            remove_graph_safely(session, after_graph_id)
        if before_added:
            remove_graph_safely(session, before_graph_id)


def benchmark(repeat_count, warmup_count, device_id, matmul_count, shape):
    ge_api = GeApi()
    ret = ge_api.ge_initialize({
        "ge.exec.deviceId": str(device_id),
        "ge.graphRunMode": "0"
    })
    if ret != 0:
        print(f"[Error] GEInitialize failed, ret: {ret}")
        return ret

    session = Session()
    try:
        benchmark_one_shape(session, shape, 0, repeat_count, warmup_count, matmul_count)
        return 0
    finally:
        ge_api.ge_finalize()


def make_preset_shapes(preset):
    if preset == "default":
        return DEFAULT_SWEEP_SHAPES
    if preset == "n_sweep":
        return [ShapeConfig(100, 1033, n) for n in range(2, 32)]
    if preset == "k_sweep":
        shapes = []
        for m in [100, 256, 512]:
            for k in [1024, 1033, 1536, 2048, 4096]:
                for n in [6, 15, 31]:
                    shapes.append(ShapeConfig(m, k, n))
        return shapes
    raise ValueError(f"Invalid sweep preset: {preset}. Valid presets: {', '.join(SWEEP_PRESET_NAMES)}")


def parse_shape_list(text, preset):
    if not text:
        return make_preset_shapes(preset)

    shapes = []
    for item in text.split(";"):
        item = item.strip()
        if not item:
            continue
        parts = item.replace("x", ",").replace("X", ",").split(",")
        if len(parts) != 3:
            raise ValueError(f"Invalid shape item: {item}. Expected format: M,K,N")
        shapes.append(ShapeConfig(int(parts[0]), int(parts[1]), int(parts[2])))
    return shapes


def print_shape_condition(shape):
    is_mini_n = shape.k >= 1000 and 1 < shape.n < 32 and (shape.n * 4) % 32 != 0
    status = "hit" if is_mini_n else "miss"
    print(f"[ShapeCondition] m={shape.m}, k={shape.k}, n={shape.n}, mini-N condition: {status}")


def write_sweep_csv(csv_path, rows):
    fieldnames = [
        "m", "k", "n", "matmul_count", "repeat", "warmup",
        "before_avg_ms", "after_avg_ms", "before_total_ms", "after_total_ms",
        "speedup", "improvement_percent", "max_abs_diff", "max_rel_diff"
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def shape_sweep(repeat_count, warmup_count, device_id, matmul_count, shapes, csv_path):
    ge_api = GeApi()
    ret = ge_api.ge_initialize({
        "ge.exec.deviceId": str(device_id),
        "ge.graphRunMode": "0"
    })
    if ret != 0:
        print(f"[Error] GEInitialize failed, ret: {ret}")
        return ret

    session = Session()
    rows = []
    try:
        for index, shape in enumerate(shapes):
            print(f"\n=== Shape sweep {index + 1}/{len(shapes)} ===")
            print_shape_condition(shape)
            result = benchmark_one_shape(
                session=session,
                shape=shape,
                graph_id_base=0,
                repeat_count=repeat_count,
                warmup_count=warmup_count,
                matmul_count=matmul_count,
                print_detail=True
            )
            rows.append(result)
    finally:
        ge_api.ge_finalize()

    rows.sort(key=lambda item: item["improvement_percent"], reverse=True)
    write_sweep_csv(csv_path, rows)
    print("\n=== Shape sweep summary, sorted by improvement ===")
    for row in rows:
        print(f"m={row['m']}, k={row['k']}, n={row['n']}, "
              f"before={row['before_avg_ms']:.6f} ms, after={row['after_avg_ms']:.6f} ms, "
              f"speedup={row['speedup']:.6f}x, improvement={row['improvement_percent']:.6f}%")
    print(f"[Success] shape sweep csv saved to {csv_path}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["dump", "bench", "run", "sweep"], nargs="?", default="dump")
    parser.add_argument("--repeat", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--device-id", default=os.environ.get("ASCEND_DEVICE_ID", "0"))
    parser.add_argument("--matmul-count", type=int, default=int(os.environ.get(
        "MATMUL_BENCH_COUNT", str(DEFAULT_BENCH_MATMUL_COUNT))))
    parser.add_argument("--m", type=int, default=int(os.environ.get("MATMUL_M", str(DEFAULT_SHAPE.m))))
    parser.add_argument("--k", type=int, default=int(os.environ.get("MATMUL_K", str(DEFAULT_SHAPE.k))))
    parser.add_argument("--n", type=int, default=int(os.environ.get("MATMUL_N", str(DEFAULT_SHAPE.n))))
    parser.add_argument("--sweep-shapes", default=os.environ.get("MATMUL_SWEEP_SHAPES", ""))
    parser.add_argument("--sweep-preset", default=os.environ.get("MATMUL_SWEEP_PRESET", "default"),
                        choices=SWEEP_PRESET_NAMES)
    parser.add_argument("--csv", default=os.environ.get(
        "MATMUL_SWEEP_CSV", "matmul_transpose_const_shape_sweep_py.csv"))
    args = parser.parse_args()

    shape = ShapeConfig(args.m, args.k, args.n)
    if args.command == "dump":
        dump_graphs(shape)
        print("Dump before-pass and after-pass python graphs finished")
        return 0

    if args.command == "sweep":
        return shape_sweep(
            repeat_count=max(args.repeat, 1),
            warmup_count=max(args.warmup, 0),
            device_id=args.device_id,
            matmul_count=max(args.matmul_count, 1),
            shapes=parse_shape_list(args.sweep_shapes, args.sweep_preset),
            csv_path=args.csv
        )

    print_shape_condition(shape)
    dump_graphs(shape)
    return benchmark(
        repeat_count=max(args.repeat, 1),
        warmup_count=max(args.warmup, 0),
        device_id=args.device_id,
        matmul_count=max(args.matmul_count, 1),
        shape=shape
    )


if __name__ == "__main__":
    raise SystemExit(main())
