/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/model_dump_c_api.h"
#include <new>
#include "framework/runtime/dump/dfx_interface.h"
#include "framework/runtime/dump/model_dump_manager.h"
#include "framework/common/debug/ge_log.h"

namespace {
constexpr int32_t PARAM_INVALID = 0x07FFFFFF;
constexpr int32_t SUCCESS = 0;

void DestroyManager(void *manager) {
  delete static_cast<ge::dump::ModelDumpManager *>(manager);
}

int32_t SetModelInfo(void *manager, const ge::dump::ModelDfxInfo *model_info) {
  if ((manager == nullptr) || (model_info == nullptr)) {
    return PARAM_INVALID;
  }
  ge::dump::ModelDumpInfo dump_info{};
  dump_info.model_id = model_info->model_id;
  dump_info.model_name = model_info->model_name;
  dump_info.root_graph_name = model_info->root_graph_name;
  dump_info.device_id = model_info->device_id;
  dump_info.rt_model_handle = model_info->rt_model_handle;
  dump_info.step_id_addr = model_info->step_id_addr;
  dump_info.loop_cond_addr = model_info->loop_cond_addr;
  dump_info.iterations_per_loop_addr = model_info->iterations_per_loop_addr;
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->SetModelDumpInfo(dump_info));
}

int32_t ReportModelLoadBegin(void *manager) {
  if (manager == nullptr) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->ReportModelLoadBegin());
}

int32_t ReportModelLoadEnd(void *manager) {
  if (manager == nullptr) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->ReportModelLoadEnd());
}

int32_t DispatchDfxInfo(void *manager) {
  if (manager == nullptr) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->DispatchDumpInfo());
}

int32_t IsDataDumpEnabledImpl(void *manager, const char *op_name, uint8_t *is_data_dump) {
  if ((manager == nullptr) || (is_data_dump == nullptr)) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->IsDataDumpEnabled(op_name,
                                                                                                    is_data_dump));
}

int32_t ReportTaskPreprocess(void *manager, const Om2TaskInfo *task_info) {
  if ((manager == nullptr) || (task_info == nullptr)) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->PreprocessOm2TaskInfo(*task_info));
}

int32_t ReportTaskPostprocess(void *manager, const Om2TaskInfo *task_info) {
  if ((manager == nullptr) || (task_info == nullptr)) {
    return PARAM_INVALID;
  }
  return static_cast<int32_t>(static_cast<ge::dump::ModelDumpManager *>(manager)->AddOm2TaskInfo(*task_info));
}

int32_t GetOpDescInfo(void *manager, const ge::OpDescInfoId *op_id, ge::OpDescInfo *op_info) {
  if ((manager == nullptr) || (op_id == nullptr) || (op_info == nullptr)) {
    return PARAM_INVALID;
  }
  return static_cast<ge::dump::ModelDumpManager *>(manager)->GetOpDescInfo(*op_id, *op_info) ? SUCCESS
                                                                                             : ge::FAILED;
}

ge::dump::DfxContext *GetDfxContext(void *instance_handle) {
  return static_cast<ge::dump::DfxContext *>(instance_handle);
}
}  // namespace

// 对外暴露的 C API 函数，需要 extern "C" 确保 C 链接
extern "C" {
int32_t OM2_DFX_EXPORT CreateDfxContext(uint32_t version,
                                        const ge::dump::Om2DfxCreateOptions *options,
                                        ge::dump::DfxContext **context) {
  if ((version != ge::dump::OM2_DFX_CONTEXT_VERSION) || (options == nullptr) || (context == nullptr)) {
    return PARAM_INVALID;
  }
  auto *manager = new (std::nothrow) ge::dump::ModelDumpManager(options->model_id);
  if (manager == nullptr) {
    return ge::FAILED;
  }
  auto *dfx_context = new (std::nothrow) ge::dump::DfxContext{};
  if (dfx_context == nullptr) {
    delete manager;
    return ge::FAILED;
  }
  manager->SetClearDfxCacheFlagAfterLoad(options->need_clear_dfx_cache != 0U);
  dfx_context->version = ge::dump::OM2_DFX_CONTEXT_VERSION;
  dfx_context->size = sizeof(ge::dump::DfxContext);
  dfx_context->manager = manager;
  dfx_context->destroy = DestroyManager;
  dfx_context->set_model_info = SetModelInfo;
  dfx_context->report_model_load_begin = ReportModelLoadBegin;
  dfx_context->report_model_load_end = ReportModelLoadEnd;
  dfx_context->dispatch_dfx_info = DispatchDfxInfo;
  dfx_context->is_data_dump_enabled = IsDataDumpEnabledImpl;
  dfx_context->report_task_preprocess = ReportTaskPreprocess;
  dfx_context->report_task_postprocess = ReportTaskPostprocess;
  dfx_context->get_op_desc_info = GetOpDescInfo;
  *context = dfx_context;
  return SUCCESS;
}

void OM2_DFX_EXPORT DestroyDfxContext(ge::dump::DfxContext *context) {
  if (context == nullptr) {
    return;
  }
  if (context->destroy != nullptr) {
    context->destroy(context->manager);
  }
  delete context;
}

int32_t OM2_DFX_EXPORT InitDfxGlobal() {
  return static_cast<int32_t>(ge::dump::ModelDumpManager::GlobalInit());
}

int32_t OM2_C_API_EXPORT ReportDfxTaskPreprocess(uint32_t model_id,
                                                 void* instance_handle,
                                                 const struct Om2TaskInfo* task_info,
                                                 const void* extended_attrs,
                                                 size_t extended_attrs_size) {
  (void)model_id;

  if ((extended_attrs != nullptr) || (extended_attrs_size != 0U)) {
    GELOGW("Extended attrs is reserved and must be null, skip preprocess");
    return PARAM_INVALID;
  }

  auto *context = GetDfxContext(instance_handle);
  if ((context == nullptr) || (context->report_task_preprocess == nullptr)) {
    return SUCCESS;
  }
  return context->report_task_preprocess(context->manager, task_info);
}

int32_t OM2_C_API_EXPORT ReportDfxTaskPostprocess(uint32_t model_id,
                                                  void* instance_handle,
                                                  const struct Om2TaskInfo* task_info,
                                                  const void* extended_attrs,
                                                  size_t extended_attrs_size) {
  (void)model_id;

  if ((extended_attrs != nullptr) || (extended_attrs_size != 0U)) {
    GELOGW("Extended attrs is reserved and must be null, skip postprocess");
    return PARAM_INVALID;
  }

  auto *context = GetDfxContext(instance_handle);
  if ((context == nullptr) || (context->report_task_postprocess == nullptr)) {
    return SUCCESS;
  }
  return context->report_task_postprocess(context->manager, task_info);
}

int32_t OM2_C_API_EXPORT IsDataDumpEnabled(uint32_t model_id,
                                           void* instance_handle,
                                           const char* op_name,
                                           uint8_t* is_data_dump) {
  (void)model_id;

  if (is_data_dump == nullptr) {
    return PARAM_INVALID;
  }
  auto *context = GetDfxContext(instance_handle);
  if ((context == nullptr) || (context->is_data_dump_enabled == nullptr)) {
    *is_data_dump = 0U;
    return SUCCESS;
  }
  return context->is_data_dump_enabled(context->manager, op_name, is_data_dump);
}

}  // extern "C"
