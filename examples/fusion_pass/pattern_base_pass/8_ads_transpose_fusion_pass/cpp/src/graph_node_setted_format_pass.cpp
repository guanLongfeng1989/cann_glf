/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * @file graph_node_setted_format_pass.cpp
 * @brief 从 custom_formats.cfg 读取算子格式配置，修改图中对应算子输入/输出 format，
 *        并通过 CheckOpSupported 校验修改是否合法。
 *
 * custom_formats.cfg 配置格式（简单文本）：
 *
 *   [OpName1]
 *   input.0=FORMAT_ND
 *   input.1=FORMAT_NHWC
 *   output.0=FORMAT_NCHW
 *
 *   [OpName2]
 *   input.0=FORMAT_FRACTAL_NZ
 *   output.0=FORMAT_FRACTAL_NZ
 *
 * - 以 [OpName] 作为 section 分隔
 * - input.<index>=<format> 或 output.<index>=<format>
 * - format 值参考 ge::Format 枚举（如 FORMAT_ND, FORMAT_NCHW, FORMAT_NHWC, FORMAT_FRACTAL_NZ 等）
 * - 空行和 # 开头的注释行会被忽略
 *
 * CheckOpSupported 校验逻辑参考：
 *   compiler/engines/nn_engine/.../builtin_pass/user_semantic_inference.cc
 *   模式：修改 format → CheckOpSupported → 不支持则回退
 */

#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "ge/fusion/pass/pattern_fusion_pass.h"
#include "graph/utils/node_adapter.h"
#include "framework/common/ge_inner_error_codes.h"

using namespace ge;
using namespace fusion;

namespace {

// ---------- Format 字符串映射表 ----------

/**
 * @brief 将格式字符串（如 "FORMAT_ND"）转换为 ge::Format 枚举值
 */
bool ParseFormatString(const std::string &format_str, Format &out_format) {
  static const std::unordered_map<std::string, Format> kFormatMap = {
    {"FORMAT_ND",                        FORMAT_ND},
    {"FORMAT_NCHW",                      FORMAT_NCHW},
    {"FORMAT_NHWC",                      FORMAT_NHWC},
    {"FORMAT_HWCN",                      FORMAT_HWCN},
    {"FORMAT_CHWN",                      FORMAT_CHWN},
    {"FORMAT_NC1HWC0",                   FORMAT_NC1HWC0},
    {"FORMAT_FRACTAL_Z",                 FORMAT_FRACTAL_Z},
    {"FORMAT_FRACTAL_NZ",                FORMAT_FRACTAL_NZ},
    {"FORMAT_NC1C0HWPACK",               FORMAT_NC1C0HWPACK},
    {"FORMAT_NC1HWC0_C04",               FORMAT_NC1HWC0_C04},
    {"FORMAT_FRACTAL_Z_C04",             FORMAT_FRACTAL_Z_C04},
    {"FORMAT_NDHWC",                     FORMAT_NDHWC},
    {"FORMAT_NCDHW",                     FORMAT_NCDHW},
    {"FORMAT_DHWCN",                     FORMAT_DHWCN},
    {"FORMAT_DHWNC",                     FORMAT_DHWNC},
    {"FORMAT_FRACTAL_Z_3D",              FORMAT_FRACTAL_Z_3D},
    {"FORMAT_NDC1HWC0",                  FORMAT_NDC1HWC0},
    {"FORMAT_FRACTAL_Z_3D_TRANSPOSE",    FORMAT_FRACTAL_Z_3D_TRANSPOSE},
  };

  auto it = kFormatMap.find(format_str);
  if (it != kFormatMap.end()) {
    out_format = it->second;
    return true;
  }
  return false;
}

// ---------- 配置数据结构 ----------

struct FormatConfig {
  std::unordered_map<uint32_t, Format> input_formats;
  std::unordered_map<uint32_t, Format> output_formats;
};

// ---------- 配置文件解析 ----------

std::string Trim(const std::string &str) {
  size_t start = str.find_first_not_of(" \t\r\n");
  if (start == std::string::npos) {
    return "";
  }
  size_t end = str.find_last_not_of(" \t\r\n");
  return str.substr(start, end - start + 1);
}

/**
 * @brief 从 custom_formats.cfg 解析算子格式配置
 * @param filename 配置文件名（当前工作目录）
 * @return op_name -> FormatConfig 的映射表
 */
std::unordered_map<std::string, FormatConfig> ParseConfigFile(const std::string &filename) {
  std::unordered_map<std::string, FormatConfig> op_configs;
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cout << "[GraphNodeSettedFormatPass] Cannot open config file: " << filename << std::endl;
    return op_configs;
  }

  std::string current_op;
  std::string line;
  size_t line_num = 0;

  while (std::getline(file, line)) {
    ++line_num;
    std::string trimmed = Trim(line);

    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }

    // 解析 section: [OpName]
    if (trimmed[0] == '[') {
      size_t close = trimmed.find(']');
      if (close == std::string::npos) {
        std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                  << ": missing ']' in section header" << std::endl;
        continue;
      }
      current_op = trimmed.substr(1, close - 1);
      if (current_op.empty()) {
        std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                  << ": empty op name" << std::endl;
        continue;
      }
      op_configs.try_emplace(current_op);
      continue;
    }

    // 解析 key=value
    size_t eq_pos = trimmed.find('=');
    if (eq_pos == std::string::npos) {
      std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                << ": missing '='" << std::endl;
      continue;
    }

    if (current_op.empty()) {
      std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                << ": key=value before any [section]" << std::endl;
      continue;
    }

    std::string key = Trim(trimmed.substr(0, eq_pos));
    std::string value = Trim(trimmed.substr(eq_pos + 1));

    bool is_input = (key.compare(0, 6, "input.") == 0);
    bool is_output = (key.compare(0, 7, "output.") == 0);

    if (!is_input && !is_output) {
      std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                << ": key must start with 'input.' or 'output.'" << std::endl;
      continue;
    }

    std::string idx_str = is_input ? key.substr(6) : key.substr(7);
    uint32_t idx;
    try {
      idx = static_cast<uint32_t>(std::stoul(idx_str));
    } catch (const std::exception &) {
      std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                << ": invalid index '" << idx_str << "'" << std::endl;
      continue;
    }

    Format fmt;
    if (!ParseFormatString(value, fmt)) {
      std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
                << ": unknown format string '" << value << "'" << std::endl;
      continue;
    }

    if (is_input) {
      op_configs[current_op].input_formats[idx] = fmt;
    } else {
      op_configs[current_op].output_formats[idx] = fmt;
    }
  }

  std::cout << "[GraphNodeSettedFormatPass] Parsed " << op_configs.size()
            << " op config(s) from " << filename << std::endl;
  return op_configs;
}

// ---------- CheckOpSupported ----------

/**
 * @brief 校验算子当前的输入/输出格式组合是否被 AI Core 支持。
 *
 * 参考 user_semantic_inference.cc 中的使用方式：
 *   1. 修改 tensor 的 format
 *   2. 调用 CheckOpSupported(node) 校验
 *   3. 若返回 false，回退修改并报错
 *
 * 实现：通过 NodeAdapter::GNode2Node 获取底层 ge::NodePtr，
 *       再遍历所有 OpsKernelInfoStore 调用 CheckSupported。
 *
 * @param gnode 待校验的图节点（GNode 引用）
 * @param out_reason 输出：不支持的原因描述
 * @return true 支持, false 不支持
 */
bool CheckOpSupported(const GNode &gnode, std::string &out_reason) {
  // 通过 NodeAdapter 将 GNode 转换为 ge::NodePtr
  auto node_ptr = NodeAdapter::GNode2Node(gnode);
  if (node_ptr == nullptr) {
    out_reason = "GNode2Node returned nullptr";
    return false;
  }

  // 遍历所有已注册的 OpsKernelInfoStore 进行校验
  auto &kernel_mgr = OpsKernelManager::GetInstance();
  for (const auto &[store_name, store] : kernel_mgr.GetAllOpsKernelInfoStores()) {
    if (store == nullptr) {
      continue;
    }
    std::string reason;
    if (store->CheckSupported(node_ptr, reason)) {
      return true;
    }
    // 收集第一个不支持的原因
    if (out_reason.empty() && !reason.empty()) {
      out_reason = reason;
    }
  }

  if (out_reason.empty()) {
    out_reason = "no kernel store supports this op";
  }
  return false;
}

// ---------- 格式修改与校验 ----------

/**
 * @brief 对单个节点根据 FormatConfig 修改输入/输出 format，并通过 CheckOpSupported 校验。
 *
 * 流程（参考 user_semantic_inference.cc）：
 *   1. 备份当前 format
 *   2. 修改 input format
 *   3. 修改 output format
 *   4. CheckOpSupported 校验 → 不支持则回退
 *
 * @param node 目标节点
 * @param config 该算子对应的格式配置
 * @param node_name 节点名（用于日志）
 * @return true 修改成功并通过校验, false 修改不可行（已回退）
 */
bool ApplyFormatAndCheck(GNode &node, const FormatConfig &config, const std::string &node_name) {
  // ----- Step 1: 备份当前 input/output format -----
  std::unordered_map<uint32_t, Format> backup_input_formats;
  std::unordered_map<uint32_t, Format> backup_output_formats;

  for (const auto &[idx, fmt] : config.input_formats) {
    TensorDesc desc;
    if (node.GetInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
                << "]: cannot get input desc at index " << idx << std::endl;
      return false;
    }
    backup_input_formats[idx] = desc.GetFormat();
  }

  for (const auto &[idx, fmt] : config.output_formats) {
    TensorDesc desc;
    if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
                << "]: cannot get output desc at index " << idx << std::endl;
      return false;
    }
    backup_output_formats[idx] = desc.GetFormat();
  }

  // ----- Step 2: 修改 input format -----
  for (const auto &[idx, fmt] : config.input_formats) {
    TensorDesc desc;
    if (node.GetInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      return false;
    }
    desc.SetFormat(fmt);
    if (node.UpdateInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
                << "]: failed to update input desc " << idx << std::endl;
      return false;
    }
  }

  // ----- Step 3: 修改 output format -----
  for (const auto &[idx, fmt] : config.output_formats) {
    TensorDesc desc;
    if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      // 回退 input format
      for (const auto &[bidx, bfmt] : backup_input_formats) {
        TensorDesc bdesc;
        if (node.GetInputDesc(static_cast<int64_t>(bidx), bdesc) == GRAPH_SUCCESS) {
          bdesc.SetFormat(bfmt);
          node.UpdateInputDesc(static_cast<int64_t>(bidx), bdesc);
        }
      }
      return false;
    }
    desc.SetFormat(fmt);
    if (node.UpdateOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      // 回退 input format
      for (const auto &[bidx, bfmt] : backup_input_formats) {
        TensorDesc bdesc;
        if (node.GetInputDesc(static_cast<int64_t>(bidx), bdesc) == GRAPH_SUCCESS) {
          bdesc.SetFormat(bfmt);
          node.UpdateInputDesc(static_cast<int64_t>(bidx), bdesc);
        }
      }
      return false;
    }
  }

  // ----- Step 4: CheckOpSupported 校验（参考 user_semantic_inference.cc）-----
  std::string reason;
  if (!CheckOpSupported(node, reason)) {
    std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
              << "]: CheckOpSupported FAILED! Reason: " << reason << std::endl;
    std::cout << "[GraphNodeSettedFormatPass] Rollback format changes for node[" << node_name << "]" << std::endl;

    // 回退修改
    for (const auto &[idx, fmt] : backup_input_formats) {
      TensorDesc desc;
      if (node.GetInputDesc(static_cast<int64_t>(idx), desc) == GRAPH_SUCCESS) {
        desc.SetFormat(fmt);
        node.UpdateInputDesc(static_cast<int64_t>(idx), desc);
      }
    }
    for (const auto &[idx, fmt] : backup_output_formats) {
      TensorDesc desc;
      if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) == GRAPH_SUCCESS) {
        desc.SetFormat(fmt);
        node.UpdateOutputDesc(static_cast<int64_t>(idx), desc);
      }
    }
    return false;
  }

  std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
            << "]: format applied and CheckOpSupported passed" << std::endl;
  return true;
}

}  // namespace

// =============================================================================
// GraphNodeSettedFormatPass 主类
// =============================================================================

/**
 * GraphNodeSettedFormatPass
 *
 * 功能：
 *   1. 读取当前工作目录下的 custom_formats.cfg，解析算子格式配置。
 *   2. 遍历图中所有节点，以算子类型名匹配配置，修改对应算子的输入/输出 format。
 *   3. 每修改完一个算子，调用 CheckOpSupported 校验算子是否支持该格式组合；
 *      若不支持，回退该算子的修改，打印算子名和对应配置，返回 FAILED 并回滚整个图。
 *
 * 参考：
 *   - 格式修改 API：参考同目录 DataTransposeFusionPass / ExtendConvTransposeFusionPass
 *   - CheckOpSupported 模式：参考 compiler/engines/nn_engine/.../user_semantic_inference.cc
 */
class GraphNodeSettedFormatPass : public FusionBasePass {
 public:
  Status Run(GraphPtr &graph, CustomPassContext &pass_context) override {
    std::cout << "GraphNodeSettedFormatPass is starting" << std::endl;

    // ----- 1. 解析配置文件 -----
    auto op_configs = ParseConfigFile("custom_formats.cfg");
    if (op_configs.empty()) {
      std::cout << "[GraphNodeSettedFormatPass] No op configs parsed, pass does nothing" << std::endl;
      return SUCCESS;
    }

    // ----- 2. 备份原图（任一个节点失败时回滚整个图）-----
    Graph origin_graph = *graph;

    // ----- 3. 遍历图中所有节点 -----
    bool any_failed = false;
    for (auto &node : graph->GetDirectNode()) {
      AscendString node_type;
      if (node.GetType(node_type) != GRAPH_SUCCESS) {
        continue;
      }

      std::string type_str = node_type.GetString();
      auto config_it = op_configs.find(type_str);
      if (config_it == op_configs.end()) {
        continue;  // 该算子类型不在配置中，跳过
      }

      AscendString node_name_asc;
      std::string node_name = (node.GetName(node_name_asc) == GRAPH_SUCCESS)
                                  ? node_name_asc.GetString()
                                  : type_str;

      std::cout << "[GraphNodeSettedFormatPass] Processing node[" << node_name
                << "] (type=" << type_str << ")" << std::endl;

      if (!ApplyFormatAndCheck(node, config_it->second, node_name)) {
        // 打印该节点对应的配置，方便定位问题
        std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
                  << "] check failed. Config was:" << std::endl;
        for (const auto &[idx, fmt] : config_it->second.input_formats) {
          std::cout << "  input." << idx << " = " << static_cast<int>(fmt) << std::endl;
        }
        for (const auto &[idx, fmt] : config_it->second.output_formats) {
          std::cout << "  output." << idx << " = " << static_cast<int>(fmt) << std::endl;
        }
        any_failed = true;
      }
    }

    // ----- 4. 如果任一个节点失败，回滚整个图并返回 FAILED -----
    if (any_failed) {
      std::cout << "[GraphNodeSettedFormatPass] Some nodes failed check, rolling back entire graph" << std::endl;
      *graph = origin_graph;
      return FAILED;
    }

    std::cout << "GraphNodeSettedFormatPass completed successfully" << std::endl;
    return SUCCESS;
  }
};

REG_FUSION_PASS(GraphNodeSettedFormatPass).Stage(CustomPassStage::kAfterOriginGraphOptimize);
