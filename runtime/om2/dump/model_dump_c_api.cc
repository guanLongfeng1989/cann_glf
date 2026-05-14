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
#include "framework/runtime/dump/model_dump_manager.h"
#include "framework/common/debug/ge_log.h"

namespace {
constexpr int32_t PARAM_INVALID = 0x07FFFFFF;
constexpr int32_t SUCCESS = 0;
}  // namespace

// 注意：ge::dump::xxx 与 C 结构体是同一个类型（using 别名），直接传指针即可


int32_t GeModelDumpManagerSetModelInfo(uint32_t model_id,
                                        void* instance_handle,
                                        const struct ModelDumpInfo* model_info,
                                        const void* extended_attrs,
                                        size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (model_info == nullptr)) {
    GELOGW("ModelDumpManager handle or model_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->SetModelDumpInfo(*model_info));
}

int32_t ReportTaskInfo(uint32_t model_id,
                                      void* instance_handle,
                                      const struct Om2TaskInfo* task_info,
                                      const void* extended_attrs,
                                      size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (task_info == nullptr)) {
    GELOGW("ModelDumpManager handle or task_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->AddOm2TaskInfo(*task_info));
}

int32_t IsDataDumpEnabled(uint32_t model_id,
                          void* instance_handle,
                          const char* op_name,
                          uint8_t* is_data_dump) {
  (void)model_id;

  if ((instance_handle == nullptr) || (is_data_dump == nullptr)) {
    GELOGW("ModelDumpManager handle or is_data_dump is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->IsDataDumpEnabled(op_name, is_data_dump));
}

int32_t GeModelDumpManagerDispatchDumpInfo(uint32_t model_id,
                                            void* instance_handle,
                                            const void* extended_attrs,
                                            size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if (instance_handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  return static_cast<int32_t>(manager->DispatchDumpInfo());
}

int32_t GeModelDumpManagerGetOpDescInfo(uint32_t model_id,
                                         void* instance_handle,
                                         uint32_t task_id,
                                         uint32_t stream_id,
                                         void* op_info,
                                         const void* extended_attrs,
                                         size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if ((instance_handle == nullptr) || (op_info == nullptr)) {
    GELOGW("ModelDumpManager handle or op_info is null, skip");
    return PARAM_INVALID;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  auto* ge_op_info = static_cast<ge::OpDescInfo*>(op_info);
  return static_cast<int32_t>(manager->GetOpDescInfo(task_id, stream_id, *ge_op_info));
}

void GeModelDumpManagerClear(uint32_t model_id,
                              void* instance_handle,
                              const void* extended_attrs,
                              size_t extended_attrs_size) {
  // 预留参数
  (void)model_id;
  (void)extended_attrs;
  (void)extended_attrs_size;

  if (instance_handle == nullptr) {
    GELOGW("ModelDumpManager handle is null, skip");
    return;
  }

  auto* manager = static_cast<ge::dump::ModelDumpManager*>(instance_handle);
  manager->Clear();
}
