/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_TASK_CODE_BUILDER_DATA_TYPES_H_
#define AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_TASK_CODE_BUILDER_DATA_TYPES_H_

#include <cstdint>
#include <vector>
#include <string>
#include <unordered_map>

#include "common/om2/codegen/om2_codegen_types.h"
#include "graph/op_desc.h"
#include "proto/task.pb.h"

namespace ge {

// shape 维度数的上限（与 OpArgInfo.tensor.shape 数组大小一致）
constexpr size_t kShapeMaxDims = 8U;

// OpArgType 枚举 - 与 generated code 中的 OpArgType 保持一致
enum OpArgType : int32_t {
  OP_ARG_INPUT = 0,
  OP_ARG_OUTPUT = 1,
  OP_ARG_WORKSPACE = 2,
  OP_ARG_CONST_TENSOR = 3,
  OP_ARG_LEVEL1_DESC = 4,
  OP_ARG_SHAPE_INFO = 5,
  OP_ARG_CUSTOM_VALUE = 6,
  OP_ARG_PLACEHOLDER = 7,
  OP_ARG_OPTIONAL_EMPTY = 8,
  OP_ARG_FFTS_ADDR = 9,
  OP_ARG_EVENT_ADDR = 10,
  OP_ARG_OVERFLOW_ADDR = 11,
  OP_ARG_TILING = 12,
  OP_ARG_RAW_ADDR = 13,
};

// 算子参数构建数据 —— TaskCodeBuilder 子类填充后，由 BuildOpArgList() 转换为 OpArgInfo 数组 AST
struct OpArgDesc {
  int32_t type{0};                       // OpArgType 枚举值（INPUT/OUTPUT/WORKSPACE/TILING/...）
  uint32_t mem_src{0U};                  // 内存来源（0=设备内存，0xFFFFFFFF=session，≥1=常量数组索引）
  uint64_t offset{0U};                   // 内存偏移量
  uint64_t size{0U};                     // 数据大小（字节），INPUT/OUTPUT/WORKSPACE 使用
  int32_t data_type{0};                  // 数据类型（INPUT/OUTPUT）
  int32_t format{0};                     // 数据格式（INPUT/OUTPUT）
  std::vector<int64_t> shape_dims;       // shape 维度数组（INPUT/OUTPUT）
  bool has_tensor_info{false};           // 是否有 tensor 元数据（无则不生成 data 字段）
  uint64_t custom_value{0U};             // 自定义值（LEVEL1_DESC/SHAPE_INFO/CUSTOM_VALUE/EVENT_ADDR）
  std::vector<uint8_t> raw_data;         // Tiling 原始二进制数据
  std::vector<int64_t> shape_info_data;  // Shape 信息数据
  uint64_t args_offset{UINT64_MAX};      // args table 内字节偏移
};

struct IoAddrRefreshRecord {
  uint64_t compile_state_io_addr_offset{0U};
  uint64_t host_offset{0U};
};

struct CustomValueEntry {
  uint64_t host_offset;  // 编译期确定的 offset（含 align_offset）
  uint64_t value;        // 编译期确定的写入值
  uint32_t size;         // 4（uint32_t）或 8（uint64_t），编译期确定
};

struct TaskSemanticContributeContext {
  ModelTaskType task_type;
  const domi::TaskDef &task_def;
  int64_t op_index{kInvalidOpIndex};
  OpDescPtr op_desc;
  const RuntimeResourceSemantic *runtime{nullptr};
  ModelIoSemantic *model_io{nullptr};
  const std::unordered_map<std::string, uint32_t> *func_handle_indices{nullptr};
  const std::unordered_map<int64_t, std::string> *weight_offset_to_varname{nullptr};
  const std::unordered_map<int64_t, std::string> *fileconst_output_offset_to_varname{nullptr};
  std::unordered_map<int64_t, OpInputEdges> *op_id_to_input_edges{nullptr};
  std::unordered_map<uint32_t, uint32_t> *op_index_to_count_map{nullptr};
  uint64_t *next_args_table_index{nullptr};
  uint64_t *next_host_args_offset{nullptr};
  uint32_t *aicpu_task_count{nullptr};
};

}  // namespace ge

#endif  // AIR_CXX_BASE_COMMON_OM2_CODEGEN_TASK_CODE_BUILDER_TASK_CODE_BUILDER_DATA_TYPES_H_
