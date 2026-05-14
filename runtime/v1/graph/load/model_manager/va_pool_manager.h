/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_VA_POOL_MANAGER_H_
#define GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_VA_POOL_MANAGER_H_

#include <vector>
#include <memory>
#include "framework/common/ge_inner_error_codes.h"

namespace ge {
struct VaPoolSegment {
  void *va_base = nullptr;
  size_t va_size = 0;
  size_t va_used_offset = 0;
  std::unique_ptr<uint8_t[]> host_args;
  uint8_t *host_args_ptr = nullptr;
  size_t host_args_size = 0;
  size_t host_used_offset = 0;
  void *physical_mem = nullptr;
  bool bound = false;
};

struct AllocationResult {
  void *va_ptr = nullptr;
  void *host_addr = nullptr;
  size_t size = 0;
  uint32_t segment_id = 0;
  size_t total_allocated = 0;
};

struct InitResult {
  size_t built_in_len = 0;
  size_t pool_size = 0;
};

class VaPoolManager {
 public:
  VaPoolManager() = default;
  ~VaPoolManager();
  
  Status Init(uint32_t device_id, size_t built_in_total_len,
              size_t initial_pool_size = 16UL * 1024UL * 1024UL);
  
  Status Allocate(size_t size, AllocationResult &result);
  
  struct SegDefaultInfo {
    std::unique_ptr<uint8_t[]> host_args;
    uint64_t va_base;
  };
  SegDefaultInfo GetDefaultSegInfo();
  
  Status BindAllPhysicalMemory();
  
  size_t GetSegDefaultUsedOffset() const;
  size_t GetBuiltInTotalLen() const;
  bool HasCustomOp() const { return has_custom_op_; }
  
  Status H2DExtendedSegments(void *stream, bool is_async_mode);
  void Release();
  
 private:
  Status ExpandWithNewSegment(size_t min_size);
  
  std::vector<VaPoolSegment> segments_;
  uint32_t device_id_ = 0;
  bool has_custom_op_ = false;
  size_t built_in_total_len_ = 0;
};
}  // namespace ge
#endif