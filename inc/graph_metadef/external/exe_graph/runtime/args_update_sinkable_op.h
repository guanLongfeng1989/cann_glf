/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_
#define METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_

#include "graph/custom_op.h"
#include "exe_graph/runtime/update_args_context.h"

namespace ge {
/**
 * ArgsUpdateSinkableOp: Interface for Mode B operators to control args refresh
 * 
 * Operators inheriting this interface will be called by framework during execution
 * to update args content (addresses, parameters, etc.) before H2D copy.
 * 
 * Usage:
 * - Operator inherits ArgsUpdateSinkableOp + EagerExecuteOp (both virtual)
 * - Implements UpdateHostArgs method to write refresh content
 * - Framework calls UpdateHostArgs when I/O addresses change (up >= kUpdateModelIo)
 * 
 * Note: Mode A and Mode B are mutually exclusive - operator can only support one mode.
 */
class ArgsUpdateSinkableOp : virtual public BaseCustomOp {
 public:
  /**
   * UpdateHostArgs: Called by framework when I/O addresses change (up >= kUpdateModelIo)
   * 
   * Operator writes refresh content to host_args_buffer, framework performs H2D after return.
   * The host_args_buffer is managed by VaPoolManager, operator should NOT save pointer across executions.
   * 
   * @param ctx: UpdateArgsContext providing:
   *             - Updated I/O addresses (GetInputTensorAddr/GetOutputTensorAddr)
   *             - Fixed workspace address (GetWorkspaceAddr)
   *             - Host args buffer for writing (GetHostArgsBuffer/GetHostArgsSize)
   *             - Device args pointer (GetDeviceArgs)
   * @return: GRAPH_SUCCESS if successful
   *          GRAPH_FAILED if error (framework will terminate refresh)
   * 
   * Constraints:
   * - Called only in static execution path (v1 executor)
   * - Triggered when up >= kUpdateModelIo && model_io_hit_count != 0
   * - Operator writes content freely, framework does not impose constraints
   * - Return GRAPH_FAILED terminates subsequent refresh
   */
  virtual graphStatus UpdateHostArgs(gert::UpdateArgsContext *ctx) = 0;
  
  ~ArgsUpdateSinkableOp() override = default;
};
}  // namespace ge

#endif  // METADEF_CXX_INC_EXE_GRAPH_RUNTIME_ARGS_UPDATE_SINKABLE_OP_H_