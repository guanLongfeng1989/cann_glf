/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_EXECUTOR_C_MODEL_DESC_H_
#define GE_EXECUTOR_C_MODEL_DESC_H_
#include "framework/executor_c/ge_executor_types.h"
#include "framework/executor_c/types.h"
#include "acl/acl_rt.h"
#include "rt_external_mem.h"
#ifdef __cplusplus
extern "C" {
#endif
static inline bool CheckLenValid(const size_t total, const size_t offset, const size_t nextLen) {
  return !(nextLen > total - offset);
}
static inline aclrtMemMallocPolicy ConvertMemTypeToPolicy(uint32_t mem_type) {
  // Extract memory type (low byte) and policy flags (high bits)
  uint32_t type_bits = mem_type & 0xFF;
  uint32_t policy_bits = mem_type & ~0xFF;
  
  // Map memory type to ACL_MEM_TYPE (reverse of GetMemTypeFromPolicy)
  uint32_t acl_type = (type_bits == RT_MEMORY_DDR) ? 0x0100 : 0x1000;
  
  // Policy mapping table (reverse of g_pageMap)
  static const struct {
    uint32_t rt_policy;
    uint32_t acl_policy;
  } policy_map[] = {
    {RT_MEMORY_POLICY_HUGE_PAGE_FIRST, ACL_MEM_MALLOC_HUGE_FIRST},
    {RT_MEMORY_POLICY_HUGE_PAGE_ONLY, ACL_MEM_MALLOC_HUGE_ONLY},
    {RT_MEMORY_POLICY_DEFAULT_PAGE_ONLY, ACL_MEM_MALLOC_NORMAL_ONLY},
    {RT_MEMORY_POLICY_HUGE_PAGE_FIRST_P2P, ACL_MEM_MALLOC_HUGE_FIRST_P2P},
    {RT_MEMORY_POLICY_HUGE_PAGE_ONLY_P2P, ACL_MEM_MALLOC_HUGE_ONLY_P2P},
    {RT_MEMORY_POLICY_DEFAULT_PAGE_ONLY_P2P, ACL_MEM_MALLOC_NORMAL_ONLY_P2P}
  };
  
  // Search table for matching policy
  uint32_t acl_policy = ACL_MEM_MALLOC_HUGE_FIRST;  // default
  for (size_t i = 0; i < sizeof(policy_map) / sizeof(policy_map[0]); ++i) {
    if (policy_map[i].rt_policy == policy_bits) {
      acl_policy = policy_map[i].acl_policy;
      break;
    }
  }
  
  return (aclrtMemMallocPolicy)(acl_type | acl_policy);
}
Status GetPartInfoFromModel(const ModelData *modelData, ModelPartition *partition);
Status GetModelMemAndWeightSize(const ModelData *modelData, size_t *workSize, size_t *weightSize);
Status GetModelPartitionSize(const ModelData *modelData, GePartitionSize *mdlPartitionSize);
Status CheckOmHeadWithMem(const ModelData *model_data);
#ifdef __cplusplus
}
#endif
#endif  // GE_EXECUTOR_C_MODEL_DESC_H_
