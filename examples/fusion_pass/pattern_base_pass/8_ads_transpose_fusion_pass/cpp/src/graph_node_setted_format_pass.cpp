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
 *        若输出直连 NetOutput 则同步修改其输入 format，并通过 CheckOpSupported 校验修改是否合法。
 *
 * custom_formats.cfg 配置格式（简单文本）：
 *
 *   [NodeName1]
 *   input.0=FORMAT_ND
 *   input.1=FORMAT_NHWC
 *   output.0=FORMAT_NCHW
 *
 *   [NodeName2]
 *   input.0=FORMAT_FRACTAL_NZ
 *   output.0=FORMAT_FRACTAL_NZ
 *
 * - 以 [NodeName] 作为 section 分隔，NodeName 为图中节点的名称（node_name）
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
      {"FORMAT_ND", FORMAT_ND},
      {"FORMAT_NCHW", FORMAT_NCHW},
      {"FORMAT_NHWC", FORMAT_NHWC},
      {"FORMAT_HWCN", FORMAT_HWCN},
      {"FORMAT_CHWN", FORMAT_CHWN},
      {"FORMAT_NC1HWC0", FORMAT_NC1HWC0},
      {"FORMAT_FRACTAL_Z", FORMAT_FRACTAL_Z},
      {"FORMAT_FRACTAL_NZ", FORMAT_FRACTAL_NZ},
      {"FORMAT_NC1C0HWPACK", FORMAT_NC1C0HWPACK},
      {"FORMAT_NC1HWC0_C04", FORMAT_NC1HWC0_C04},
      {"FORMAT_FRACTAL_Z_C04", FORMAT_FRACTAL_Z_C04},
      {"FORMAT_NDHWC", FORMAT_NDHWC},
      {"FORMAT_NCDHW", FORMAT_NCDHW},
      {"FORMAT_DHWCN", FORMAT_DHWCN},
      {"FORMAT_DHWNC", FORMAT_DHWNC},
      {"FORMAT_FRACTAL_Z_3D", FORMAT_FRACTAL_Z_3D},
      {"FORMAT_NDC1HWC0", FORMAT_NDC1HWC0},
      {"FORMAT_FRACTAL_Z_3D_TRANSPOSE", FORMAT_FRACTAL_Z_3D_TRANSPOSE},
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
 * @brief 解析 section 行: [NodeName]，返回 true 表示已消费该行。
 */
bool ParseSectionLine(const std::string &trimmed, size_t line_num, std::string &current_node,
                      std::unordered_map<std::string, FormatConfig> &op_configs) {
  if (trimmed[0] != '[') {
    return false;
  }
  size_t close = trimmed.find(']');
  if (close == std::string::npos) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": missing ']' in section header"
              << std::endl;
    return true;
  }
  current_node = trimmed.substr(1, close - 1);
  if (current_node.empty()) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": empty node name" << std::endl;
    return true;
  }
  op_configs.try_emplace(current_node);
  return true;
}

/**
 * @brief 解析 key=value 行: input.<idx>=<format> 或 output.<idx>=<format>
 */
void ParseFormatKeyValue(const std::string &trimmed, size_t line_num, const std::string &current_node,
                          std::unordered_map<std::string, FormatConfig> &op_configs) {
  size_t eq_pos = trimmed.find('=');
  if (eq_pos == std::string::npos) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": missing '='" << std::endl;
    return;
  }
  if (current_node.empty()) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": key=value before any [section]"
              << std::endl;
    return;
  }

  std::string key = Trim(trimmed.substr(0, eq_pos));
  std::string value = Trim(trimmed.substr(eq_pos + 1));

  bool is_input = (key.compare(0, 6, "input.") == 0);
  bool is_output = (key.compare(0, 7, "output.") == 0);
  if (!is_input && !is_output) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num
              << ": key must start with 'input.' or 'output.'" << std::endl;
    return;
  }

  std::string idx_str = is_input ? key.substr(6) : key.substr(7);
  uint32_t idx;
  try {
    idx = static_cast<uint32_t>(std::stoul(idx_str));
  } catch (const std::exception &) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": invalid index '" << idx_str
              << "'" << std::endl;
    return;
  }

  Format fmt;
  if (!ParseFormatString(value, fmt)) {
    std::cout << "[GraphNodeSettedFormatPass] Parse error at line " << line_num << ": unknown format string '" << value
              << "'" << std::endl;
    return;
  }

  if (is_input) {
    op_configs[current_node].input_formats[idx] = fmt;
  } else {
    op_configs[current_node].output_formats[idx] = fmt;
  }
}

/**
 * @brief 从 custom_formats.cfg 解析节点格式配置
 * @param filename 配置文件名（当前工作目录）
 * @return node_name -> FormatConfig 的映射表
 */
std::unordered_map<std::string, FormatConfig> ParseConfigFile(const std::string &filename) {
  std::unordered_map<std::string, FormatConfig> op_configs;
  std::ifstream file(filename);
  if (!file.is_open()) {
    std::cout << "[GraphNodeSettedFormatPass] Cannot open config file: " << filename << std::endl;
    return op_configs;
  }

  std::string current_node;
  std::string line;
  size_t line_num = 0;

  while (std::getline(file, line)) {
    ++line_num;
    std::string trimmed = Trim(line);

    if (trimmed.empty() || trimmed[0] == '#') {
      continue;
    }

    if (ParseSectionLine(trimmed, line_num, current_node, op_configs)) {
      continue;
    }

    ParseFormatKeyValue(trimmed, line_num, current_node, op_configs);
  }

  std::cout << "[GraphNodeSettedFormatPass] Parsed " << op_configs.size() << " op config(s) from " << filename
            << std::endl;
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

// ---------- NetOutput 联动 ----------

/// NetOutput 算子类型名
constexpr const char *kNetOutputType = "NetOutput";

/**
 * @brief 回退节点的 input/output format 到备份值。
 */
void RollbackFormats(GNode &node, const std::unordered_map<uint32_t, Format> &input_backups,
                     const std::unordered_map<uint32_t, Format> &output_backups) {
  for (const auto &[idx, fmt] : input_backups) {
    TensorDesc desc;
    if (node.GetInputDesc(static_cast<int64_t>(idx), desc) == GRAPH_SUCCESS) {
      desc.SetFormat(fmt);
      node.UpdateInputDesc(static_cast<int64_t>(idx), desc);
    }
  }
  for (const auto &[idx, fmt] : output_backups) {
    TensorDesc desc;
    if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) == GRAPH_SUCCESS) {
      desc.SetFormat(fmt);
      node.UpdateOutputDesc(static_cast<int64_t>(idx), desc);
    }
  }
}

/**
 * @brief 记录对 NetOutput 节点输入格式的修改，用于回退。
 */
struct NetOutputBackup {
  GNodePtr node;           // 被修改的 NetOutput 节点
  int32_t input_index;     // 被修改的输入端口
  Format original_format;  // 原始格式
};

/**
 * @brief 当节点输出格式被修改后，检查该输出是否直连 NetOutput 节点，
 *        若是则同步修改 NetOutput 对应输入端口的格式。
 *
 * @param node 刚修改完输出格式的节点
 * @param config 该节点的格式配置（仅用 output_formats）
 * @param node_name 节点名（用于日志）
 * @param backups 输出：记录所有被修改的 NetOutput 节点信息，用于后续回退
 */
void PropagateFormatToNetOutput(GNode &node, const FormatConfig &config, const std::string &node_name,
                                 std::vector<NetOutputBackup> &backups) {
  for (const auto &[out_idx, fmt] : config.output_formats) {
    // 获取该输出端口连接的所有后继数据节点及其输入端口索引
    auto successors = node.GetOutDataNodesAndPortIndexs(static_cast<int32_t>(out_idx));
    for (const auto &[succ_node, succ_in_idx] : successors) {
      if (succ_node == nullptr) {
        continue;
      }
      AscendString succ_type;
      if (succ_node->GetType(succ_type) != GRAPH_SUCCESS) {
        continue;
      }
      if (succ_type.GetString() != kNetOutputType) {
        continue;
      }

      // 备份 NetOutput 输入端口的原始格式
      TensorDesc desc;
      if (succ_node->GetInputDesc(succ_in_idx, desc) != GRAPH_SUCCESS) {
        std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: cannot get NetOutput input desc at port "
                  << succ_in_idx << std::endl;
        continue;
      }
      backups.push_back({succ_node, succ_in_idx, desc.GetFormat()});

      // 修改 NetOutput 输入端口的格式
      desc.SetFormat(fmt);
      if (succ_node->UpdateInputDesc(succ_in_idx, desc) != GRAPH_SUCCESS) {
        std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name
                  << "]: failed to update NetOutput input desc at port " << succ_in_idx << std::endl;
        continue;
      }

      AscendString succ_name;
      std::string name_str = (succ_node->GetName(succ_name) == GRAPH_SUCCESS) ? succ_name.GetString() : "unknown";
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: propagated output." << out_idx
                << " format to NetOutput[" << name_str << "] input." << succ_in_idx << std::endl;
    }
  }
}

/**
 * @brief 回退所有通过 PropagateFormatToNetOutput 修改的 NetOutput 节点。
 */
void RollbackNetOutput(const std::vector<NetOutputBackup> &backups) {
  for (const auto &b : backups) {
    if (b.node == nullptr) {
      continue;
    }
    TensorDesc desc;
    if (b.node->GetInputDesc(b.input_index, desc) == GRAPH_SUCCESS) {
      desc.SetFormat(b.original_format);
      b.node->UpdateInputDesc(b.input_index, desc);
    }
  }
}

// ---------- 格式修改与校验 ----------

/**
 * @brief 备份节点输入/输出端口当前 format 到 backup 映射表中。
 * @return true 备份成功, false 无法获取某个 tensor desc
 */
bool BackupFormatDescs(GNode &node, const FormatConfig &config, const std::string &node_name,
                       std::unordered_map<uint32_t, Format> &input_backups,
                       std::unordered_map<uint32_t, Format> &output_backups) {
  for (const auto &[idx, fmt] : config.input_formats) {
    TensorDesc desc;
    if (node.GetInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: cannot get input desc at index " << idx
                << std::endl;
      return false;
    }
    input_backups[idx] = desc.GetFormat();
  }
  for (const auto &[idx, fmt] : config.output_formats) {
    TensorDesc desc;
    if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: cannot get output desc at index " << idx
                << std::endl;
      return false;
    }
    output_backups[idx] = desc.GetFormat();
  }
  return true;
}

/**
 * @brief 将配置中的 input/output format 应用到节点上。
 *        若 output 修改失败，会自动回退已修改的 input format。
 * @param input_backups 已备份的 input format（用于 output 失败时的回退）
 * @return true 全部应用成功, false 应用失败（input 已回退）
 */
bool ApplyFormatChanges(GNode &node, const FormatConfig &config, const std::string &node_name,
                         const std::unordered_map<uint32_t, Format> &input_backups) {
  // 修改 input format
  for (const auto &[idx, fmt] : config.input_formats) {
    TensorDesc desc;
    if (node.GetInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      return false;
    }
    desc.SetFormat(fmt);
    if (node.UpdateInputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: failed to update input desc " << idx
                << std::endl;
      return false;
    }
  }

  // 修改 output format
  for (const auto &[idx, fmt] : config.output_formats) {
    TensorDesc desc;
    if (node.GetOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      RollbackFormats(node, input_backups, {});
      return false;
    }
    desc.SetFormat(fmt);
    if (node.UpdateOutputDesc(static_cast<int64_t>(idx), desc) != GRAPH_SUCCESS) {
      RollbackFormats(node, input_backups, {});
      return false;
    }
  }
  return true;
}

/**
 * @brief 对单个节点根据 FormatConfig 修改输入/输出 format，并通过 CheckOpSupported 校验。
 *
 * 流程（参考 user_semantic_inference.cc）：
 *   1. 备份当前 format
 *   2. 修改 input/output format
 *   3. 将 output format 联动传播到直连的 NetOutput 节点
 *   4. CheckOpSupported 校验 → 不支持则回退（含 NetOutput）
 *
 * @param node 目标节点
 * @param config 该算子对应的格式配置
 * @param node_name 节点名（用于日志）
 * @return true 修改成功并通过校验, false 修改不可行（已回退）
 */
bool ApplyFormatAndCheck(GNode &node, const FormatConfig &config, const std::string &node_name) {
  // ----- Step 1-2: 备份并应用 format -----
  std::unordered_map<uint32_t, Format> backup_input_formats;
  std::unordered_map<uint32_t, Format> backup_output_formats;

  if (!BackupFormatDescs(node, config, node_name, backup_input_formats, backup_output_formats)) {
    return false;
  }
  if (!ApplyFormatChanges(node, config, node_name, backup_input_formats)) {
    return false;
  }

  // ----- Step 3: 将 output format 联动传播到直连的 NetOutput 节点 -----
  std::vector<NetOutputBackup> netoutput_backups;
  PropagateFormatToNetOutput(node, config, node_name, netoutput_backups);

  // ----- Step 4: CheckOpSupported 校验 -----
  std::string reason;
  if (!CheckOpSupported(node, reason)) {
    std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: CheckOpSupported FAILED! Reason: " << reason
              << std::endl;
    std::cout << "[GraphNodeSettedFormatPass] Rollback format changes for node[" << node_name << "]" << std::endl;

    RollbackFormats(node, backup_input_formats, backup_output_formats);
    RollbackNetOutput(netoutput_backups);
    return false;
  }

  std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "]: format applied and CheckOpSupported passed"
            << std::endl;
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
 *   1. 读取当前工作目录下的 custom_formats.cfg，解析节点格式配置。
 *   2. 遍历图中所有节点，以节点名（node_name）匹配配置，修改对应节点的输入/输出 format。
 *   3. 若配置了节点输出格式，且该输出直连 NetOutput 节点，则同步修改 NetOutput 对应输入端口格式。
 *   4. 每修改完一个节点，调用 CheckOpSupported 校验算子是否支持该格式组合；
 *      若不支持，回退该节点的修改（含 NetOutput 联动修改），打印节点名和对应配置，返回 FAILED 并回滚整个图。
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
      AscendString node_name_asc;
      if (node.GetName(node_name_asc) != GRAPH_SUCCESS) {
        continue;
      }

      std::string node_name = node_name_asc.GetString();
      auto config_it = op_configs.find(node_name);
      if (config_it == op_configs.end()) {
        continue;  // 该节点名不在配置中，跳过
      }

      AscendString node_type_asc;
      std::string node_type = (node.GetType(node_type_asc) == GRAPH_SUCCESS) ? node_type_asc.GetString() : "unknown";

      std::cout << "[GraphNodeSettedFormatPass] Processing node[" << node_name << "] (type=" << node_type << ")"
                << std::endl;

      if (!ApplyFormatAndCheck(node, config_it->second, node_name)) {
        // 打印该节点对应的配置，方便定位问题
        std::cout << "[GraphNodeSettedFormatPass] Node[" << node_name << "] check failed. Config was:" << std::endl;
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
