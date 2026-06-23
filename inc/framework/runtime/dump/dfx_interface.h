/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_FRAMEWORK_RUNTIME_DUMP_DFX_INTERFACE_H_
#define GE_FRAMEWORK_RUNTIME_DUMP_DFX_INTERFACE_H_

#include <stddef.h>
#include <stdint.h>
#include "framework/common/ge_types.h"
#include "framework/runtime/dump/model_dump_c_api.h"

#if defined(_MSC_VER)
#define OM2_DFX_EXPORT __declspec(dllexport)
#else
#define OM2_DFX_EXPORT __attribute__((visibility("default")))
#endif

namespace ge {
namespace dump {

constexpr uint32_t OM2_DFX_CONTEXT_VERSION = 1U;

struct ModelDfxInfo {
  uint32_t model_id;
  const char *model_name;
  const char *root_graph_name;
  uint32_t device_id;
  void *rt_model_handle;
  uint64_t step_id_addr;
  uint64_t loop_cond_addr;
  uint64_t iterations_per_loop_addr;
};

struct DfxContext {
  uint32_t version;
  uint32_t size;
  void *manager;
  void (*destroy)(void *manager);
  int32_t (*set_model_info)(void *manager, const ModelDfxInfo *model_info);
  int32_t (*report_model_load_begin)(void *manager);
  int32_t (*report_model_load_end)(void *manager);
  int32_t (*dispatch_dfx_info)(void *manager);
  int32_t (*is_data_dump_enabled)(void *manager, const char *op_name, uint8_t *is_data_dump);
  int32_t (*report_task_preprocess)(void *manager, const Om2TaskInfo *task_info);
  int32_t (*report_task_postprocess)(void *manager, const Om2TaskInfo *task_info);
  int32_t (*get_op_desc_info)(void *manager, const ge::OpDescInfoId *op_id, ge::OpDescInfo *op_info);
};

struct Om2DfxCreateOptions {
  uint32_t model_id;
  uint8_t need_clear_dfx_cache;
  uint8_t reserved[3];
};

using CreateDfxContextFunc = int32_t (*)(uint32_t version,
                                         const Om2DfxCreateOptions *options,
                                         DfxContext **context);
using DestroyDfxContextFunc = void (*)(DfxContext *context);
using InitDfxGlobalFunc = int32_t (*)();

}  // namespace dump
}  // namespace ge

extern "C" {
int32_t OM2_DFX_EXPORT CreateDfxContext(uint32_t version,
                                         const ge::dump::Om2DfxCreateOptions *options,
                                         ge::dump::DfxContext **context);
void OM2_DFX_EXPORT DestroyDfxContext(ge::dump::DfxContext *context);
// 进程级 DFX 全局初始化入口，由 libom2_dfx.so 导出，供 acl 层通过 dlopen 调用。
int32_t OM2_DFX_EXPORT InitDfxGlobal();
}

#endif  // GE_FRAMEWORK_RUNTIME_DUMP_DFX_INTERFACE_H_
