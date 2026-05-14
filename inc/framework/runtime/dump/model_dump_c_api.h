/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_
#define GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_

#include <stdint.h>
#include <stddef.h>
#include "framework/common/ge_visibility.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============ Tensor信息 ============
struct Om2Tensor {
    uint64_t device_address;     // 保留字段，暂时填 0
    uint64_t size;
    int32_t data_type;
    int32_t format;
    const int64_t* shape_dims;
    uint32_t shape_dims_num;
};

struct Om2TaskIoEntry {
    const struct Om2Tensor* tensor;
    uint64_t offset;             // 这个 tensor 的地址在 args buffer 中的偏移（字节）
};

// ============ 模型 Dump 信息 ============
struct ModelDumpInfo {
    uint32_t model_id;
    const char* model_name;
    const char* root_graph_name;
    uint32_t device_id;
    void* rt_model_handle;       // rtModel_t
    uint64_t step_id_addr;
    uint64_t loop_cond_addr;
    uint64_t iterations_per_loop_addr;
};

// ============ Task Dump 信息 ============
struct Om2TaskInfo {
    // 基础信息
    const char* op_name;
    const char* op_type;
    uint32_t task_id;
    uint32_t stream_id;
    uint32_t context_id;
    uint32_t thread_id;
    uint64_t op_desc_id;
    uintptr_t args_base;
    size_t args_size;

    // 输入输出
    uint32_t input_num;
    const struct Om2TaskIoEntry* inputs;
    uint32_t output_num;
    const struct Om2TaskIoEntry* outputs;

    // Workspace
    uint32_t workspace_num;
    const uint64_t* workspace_addrs;
    const uint64_t* workspace_sizes;

    // 其他
    uint32_t task_type;
    void* stream;                // rtStream_t
    uint32_t is_raw_address;
};

// ============ 弱符号接口 ============

/**
 * @brief 设置模型 Dump 信息
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param model_info 模型 Dump 信息
 * @param extended_attrs 扩展属性（预留，暂时不用）
 * @param extended_attrs_size 扩展属性大小（预留，暂时不用）
 * @return Status 状态码
 */
int32_t VISIBILITY_EXPORT GeModelDumpManagerSetModelInfo(uint32_t model_id,
                                        void* instance_handle,
                                        const struct ModelDumpInfo* model_info,
                                        const void* extended_attrs,
                                        size_t extended_attrs_size);

/**
 * @brief 添加 Task Dump 信息
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param task_info Task Dump 信息
 * @param extended_attrs 扩展属性（预留，暂时不用）
 * @param extended_attrs_size 扩展属性大小（预留，暂时不用）
 * @return Status 状态码
 */
int32_t VISIBILITY_EXPORT ReportTaskInfo(uint32_t model_id,
                                      void* instance_handle,
                                      const struct Om2TaskInfo* task_info,
                                      const void* extended_attrs,
                                      size_t extended_attrs_size);

/**
 * @brief 查询指定算子是否需要 Data Dump
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param op_name 算子名称
 * @param is_data_dump [出参]该算子是否需要 data dump，0=false, 1=true
 * @return Status 状态码
 */
int32_t VISIBILITY_EXPORT IsDataDumpEnabled(uint32_t model_id,
                                            void* instance_handle,
                                            const char* op_name,
                                            uint8_t* is_data_dump);

/**
 * @brief 下发 Dump 信息
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param extended_attrs 扩展属性（预留，暂时不用）
 * @param extended_attrs_size 扩展属性大小（预留，暂时不用）
 * @return Status 状态码
 */
int32_t VISIBILITY_EXPORT GeModelDumpManagerDispatchDumpInfo(uint32_t model_id,
                                            void* instance_handle,
                                            const void* extended_attrs,
                                            size_t extended_attrs_size);

/**
 * @brief 获取算子描述信息
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param task_id 任务 ID
 * @param stream_id 流 ID
 * @param op_info 输出的算子信息
 * @param extended_attrs 扩展属性（预留，暂时不用）
 * @param extended_attrs_size 扩展属性大小（预留，暂时不用）
 * @return Status 状态码
 */
int32_t VISIBILITY_EXPORT GeModelDumpManagerGetOpDescInfo(uint32_t model_id,
                                         void* instance_handle,
                                         uint32_t task_id,
                                         uint32_t stream_id,
                                         void* op_info,
                                         const void* extended_attrs,
                                         size_t extended_attrs_size);

/**
 * @brief 清理 Dump 资源
 * @param model_id 模型 ID（预留，暂时不用）
 * @param instance_handle ModelDumpManager 实例指针
 * @param extended_attrs 扩展属性（预留，暂时不用）
 * @param extended_attrs_size 扩展属性大小（预留，暂时不用）
 */
void VISIBILITY_EXPORT GeModelDumpManagerClear(uint32_t model_id,
                              void* instance_handle,
                              const void* extended_attrs,
                              size_t extended_attrs_size);

#ifdef __cplusplus
}
#endif

#endif  // GE_FRAMEWORK_RUNTIME_DUMP_MODEL_DUMP_C_API_H_
