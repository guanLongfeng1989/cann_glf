/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_
#define INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_

#include <memory>
#include "graph/attr_value.h"
#include "graph/gnode.h"

namespace ge {

/**
 * @brief 基于 IR 恢复的节点构建器
 *
 * 用户按其感知的算子 IR 版本，依次提供输入/输出实例名称、描述和属性；
 * 构建器基于运行环境中已注册的算子 IR 版本恢复完整 IR 定义（ir_inputs, ir_outputs,
 * ir_attr_names 等），并校验用户提供的输入/输出实例名称、顺序与恢复后的 IR 兼容。
 *
 * 执行流程：
   *   1. 参数校验
   *   2. 创建节点（有输入输出描述，无 IR 定义）
   *   3. 写入属性
   *   4. 恢复 IR 定义
   *   5. 校验输入/输出实例与恢复后的 IR 兼容
   *   6. 添加到 Graph
   *   7. 恢复成功返回 unique_ptr<GNode>；恢复失败返回 nullptr
 *
 * 约束：
 *   - 节点类型必须在 OperatorFactory 中有注册，否则 Build 返回 nullptr
 *   - 输入/输出实例需按 IR 定义顺序添加；普通/可选端口使用 IR 名，动态端口使用
 *     ir_name0, ir_name1, ... 形式的连续实例名
 *   - Builder 对象调用 Build 后不应再次使用
 *   - 本 Builder 保证返回的 GNode 携带与运行环境 IR 兼容的输入/输出 IR 元信息；
 *     不覆盖属性完备性等完备校验；如需完备校验，建议使用 ES 构图接口
 *
 */
class GE_FUNC_DEV_VISIBILITY GE_FUNC_HOST_VISIBILITY IrRecoverableNodeBuilder {
 public:
  explicit IrRecoverableNodeBuilder(Graph &graph);
  ~IrRecoverableNodeBuilder();

  IrRecoverableNodeBuilder(const IrRecoverableNodeBuilder &) = delete;
  IrRecoverableNodeBuilder &operator=(const IrRecoverableNodeBuilder &) = delete;

  /**
   * @brief 设置节点类型（必填）
   * @param type 算子类型，如 "Add"、"MatMul" 等，需在 OperatorFactory 中注册
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Type(const char_t *type);

  /**
   * @brief 设置节点名称（选填）
   * @param name 节点名称
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Name(const char_t *name);

  /**
   * @brief 添加输入实例端口
   * @param name 输入实例名称；普通/可选输入使用 IR 名，动态输入使用 ir_name0, ir_name1, ...
   * 默认 TensorDesc 为 DT_FLOAT + FORMAT_ND，若需指定数据类型或格式请使用带 desc 参数的重载
   * @return 构建器引用，支持链式调用
   *
   * @note：
   *  * 可选输入（OPTIONAL_INPUT）的使用方式：
   *   假设算子 IR 定义为 INPUT(x), INPUT(w), OPTIONAL_INPUT(bias), OUTPUT(y)：
   *   1. 不传递可选输入：仅添加必选输入，跳过 bias 即可
   *      builder.AddInput("x").AddInput("w").AddOutput("y")
   *   2. 传递有效可选输入：按 IR 顺序在必选输入之后添加，使用默认 TensorDesc
   *      builder.AddInput("x").AddInput("w").AddInput("bias").AddOutput("y")
   *   3. 传递占位可选输入：使用带 TensorDesc 的重载，传入 DT_UNDEFINED / FORMAT_RESERVED
   *      TensorDesc placeholder(Shape(), FORMAT_RESERVED, DT_UNDEFINED);
   *      builder.AddInput("x").AddInput("w").AddInput("bias", placeholder).AddOutput("y")
   *   无论哪种方式，可选输入最多只能提供一个实例，重复添加会导致校验失败。
   */
  IrRecoverableNodeBuilder &AddInput(const char_t *name);

  /**
   * @brief 添加带描述的输入实例端口
   * @param name 输入实例名称；普通/可选输入使用 IR 名，动态输入使用 ir_name0, ir_name1, ...
   * @param desc 输入张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddInput(const char_t *name, const TensorDesc &desc);

  /**
   * @brief 添加输出实例端口
   * @param name 输出实例名称；普通输出使用 IR 名，动态输出使用 ir_name0, ir_name1, ...
   * 默认 TensorDesc 为 DT_FLOAT + FORMAT_ND，若需指定数据类型或格式请使用带 desc 参数的重载
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddOutput(const char_t *name);

  /**
   * @brief 添加带描述的输出实例端口
   * @param name 输出实例名称；普通输出使用 IR 名，动态输出使用 ir_name0, ir_name1, ...
   * @param desc 输出张量描述
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &AddOutput(const char_t *name, const TensorDesc &desc);

  /**
   * @brief 设置节点属性
   * @param name 属性名称
   * @param value 属性值，通过 AttrValue::SetAttrValue 构造
   *
   * 示例：
   *   AttrValue axis;
   *   axis.SetAttrValue(static_cast<int64_t>(1));
   *   builder.Attr("axis", axis);
   *
   * Build 时先写入用户属性，再由 IR 恢复补全默认属性（不覆盖已有值）。
   *
   * @return 构建器引用，支持链式调用
   */
  IrRecoverableNodeBuilder &Attr(const char_t *name, const AttrValue &value);

  /**
   * @brief 构建节点，执行 IR 恢复，添加到 Graph
   *
   * @param[out] error_message 构建失败时的错误信息
   * @return 成功返回 unique_ptr<GNode>（已被添加到 Graph，error_message 被清空）；失败返回 nullptr
   */
  std::unique_ptr<GNode> Build(AscendString &error_message);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ge

#endif  // INC_EXTERNAL_GRAPH_IR_RECOVERABLE_NODE_BUILDER_H_
