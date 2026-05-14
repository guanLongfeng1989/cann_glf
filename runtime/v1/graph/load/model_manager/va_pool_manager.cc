/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/load/model_manager/va_pool_manager.h"
#include "acl/acl_rt.h"
#include "framework/common/util.h"
#include "graph/ge_context.h"
#include "graph/def_types.h"

namespace ge {
VaPoolManager::~VaPoolManager() {
  Release();
}

void VaPoolManager::Release() {
  for (auto &seg : segments_) {
    if (seg.bound && (seg.physical_mem != nullptr)) {
      (void)aclrtUnmapMem(seg.va_base);
      (void)aclrtFreePhysical(seg.physical_mem);
    }
    if (seg.va_base != nullptr) {
      (void)aclrtReleaseMemAddress(seg.va_base);
    }
    seg.host_args.reset();
  }
  segments_.clear();
  has_custom_op_ = false;
}

Status VaPoolManager::Init(uint32_t device_id, size_t built_in_total_len,
                            size_t initial_pool_size) {
  device_id_ = device_id;
  built_in_total_len_ = built_in_total_len;
  has_custom_op_ = true;
  
  VaPoolSegment seg0;
  seg0.va_size = initial_pool_size;
  seg0.host_args_size = initial_pool_size;
  seg0.va_used_offset = built_in_total_len;
  seg0.host_used_offset = built_in_total_len;
  
  aclError ret = aclrtReserveMemAddress(&seg0.va_base, initial_pool_size, 
                                        0, nullptr, 0);
  if (ret != ACL_SUCCESS) {
    GELOGE(FAILED, "[VaPool] aclrtReserveMemAddress failed, ret=%d, size=%zu", ret, initial_pool_size);
    return FAILED;
  }
  
  seg0.host_args = std::make_unique<uint8_t[]>(initial_pool_size);
  if (seg0.host_args == nullptr) {
    GELOGE(FAILED, "[VaPool] allocate host args failed, size=%zu", initial_pool_size);
    (void)aclrtReleaseMemAddress(seg0.va_base);
    return FAILED;
  }
  seg0.host_args_ptr = seg0.host_args.get();
  
  segments_.push_back(std::move(seg0));
  GELOGI("[VaPool] Init: device=%u, built_in_len=%zu, va_base=%p, host_args=%p",
         device_id, built_in_total_len, segments_[0].va_base, segments_[0].host_args_ptr);
  return SUCCESS;
}

Status VaPoolManager::Allocate(size_t size, AllocationResult &result) {
  if (segments_.empty()) {
    GELOGE(FAILED, "[VaPool] Not initialized");
    return FAILED;
  }
  
  auto &cur_seg = segments_.back();
  size_t remaining = cur_seg.va_size - cur_seg.va_used_offset;
  
  if (size > remaining) {
    Status ret = ExpandWithNewSegment(size);
    if (ret != SUCCESS) {
      return ret;
    }
  }
  
  auto &seg = segments_.back();
  result.va_ptr = ValueToPtr(PtrToValue(seg.va_base) + seg.va_used_offset);
  result.host_addr = seg.host_args_ptr + seg.host_used_offset;
  result.size = size;
  result.segment_id = static_cast<uint32_t>(segments_.size() - 1);
  result.total_allocated = segments_[0].va_used_offset - built_in_total_len_;
  
  seg.va_used_offset += size;
  seg.host_used_offset += size;
  
  GELOGI("[VaPool] Allocate: size=%zu, va_ptr=%p, host_addr=%p, seg_id=%u, total_alloc=%zu",
         size, result.va_ptr, result.host_addr, result.segment_id, result.total_allocated);
  return SUCCESS;
}

Status VaPoolManager::BindAllPhysicalMemory() {
  for (auto &seg : segments_) {
    if (seg.bound) {
      continue;
    }
    
    size_t actual_used = seg.va_used_offset;
    if (actual_used == 0) {
      continue;
    }
    
    aclrtPhysicalMemProp prop = {};
    prop.handleType = ACL_MEM_HANDLE_TYPE_NONE;
    prop.allocationType = ACL_MEM_ALLOCATION_TYPE_PINNED;
    prop.memAttr = ACL_HBM_MEM;
    prop.location.id = device_id_;
    prop.location.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    
    aclError ret = aclrtMallocPhysical(&seg.physical_mem, actual_used, &prop, 0);
    if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[VaPool] aclrtMallocPhysical failed, ret=%d, size=%zu", ret, actual_used);
      return FAILED;
    }
    
    ret = aclrtMapMem(seg.va_base, actual_used, 0, seg.physical_mem, 0);
    if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[VaPool] aclrtMapMem failed, ret=%d", ret);
      (void)aclrtFreePhysical(seg.physical_mem);
      seg.physical_mem = nullptr;
      return FAILED;
    }
    
    seg.bound = true;
    GELOGI("[VaPool] Bind: va_base=%p, pa=%p, size=%zu", seg.va_base, seg.physical_mem, actual_used);
  }
  return SUCCESS;
}

size_t VaPoolManager::GetSegDefaultUsedOffset() const {
  if (segments_.empty()) {
    return 0;
  }
  return segments_[0].va_used_offset;
}

size_t VaPoolManager::GetBuiltInTotalLen() const {
  return built_in_total_len_;
}

VaPoolManager::SegDefaultInfo VaPoolManager::GetDefaultSegInfo() {
  SegDefaultInfo info;
  if (segments_.empty()) {
    return info;
  }
  info.host_args = std::move(segments_[0].host_args);
  info.va_base = PtrToValue(segments_[0].va_base);
  segments_[0].host_args_ptr = info.host_args.get();
  GELOGI("[VaPool] GetDefaultSegInfo: va_base=0x%" PRIx64, info.va_base);
  return info;
}

Status VaPoolManager::H2DExtendedSegments(void *stream, bool is_async_mode) {
  for (size_t idx = 1; idx < segments_.size(); idx++) {
    auto &seg = segments_[idx];
    if (seg.va_used_offset == 0) {
      continue;
    }
    
    aclrtMemcpyKind kind = is_async_mode ? ACL_MEMCPY_HOST_TO_BUF_TO_DEVICE : ACL_MEMCPY_HOST_TO_DEVICE;
    aclError ret = aclrtMemcpyAsync(seg.va_base, seg.va_used_offset, 
                                    seg.host_args_ptr, seg.va_used_offset, kind, stream);
    if (ret != ACL_SUCCESS) {
      GELOGE(FAILED, "[VaPool] H2D failed for seg %zu, ret=%d", idx, ret);
      return FAILED;
    }
    GELOGI("[VaPool] H2D seg %zu: size=%zu, async=%d", idx, seg.va_used_offset, is_async_mode);
  }
  return SUCCESS;
}

Status VaPoolManager::ExpandWithNewSegment(size_t min_size) {
  VaPoolSegment new_seg;
  size_t new_size = std::max(min_size, 4UL * 1024UL * 1024UL);
  
  aclError ret = aclrtReserveMemAddress(&new_seg.va_base, new_size, 0, nullptr, 0);
  if (ret != ACL_SUCCESS) {
    GELOGE(FAILED, "[VaPool] Expand failed, aclrtReserveMemAddress ret=%d, size=%zu", ret, new_size);
    return FAILED;
  }
  
  new_seg.host_args = std::make_unique<uint8_t[]>(new_size);
  if (new_seg.host_args == nullptr) {
    GELOGE(FAILED, "[VaPool] Expand allocate host args failed, size=%zu", new_size);
    (void)aclrtReleaseMemAddress(new_seg.va_base);
    return FAILED;
  }
  new_seg.host_args_ptr = new_seg.host_args.get();
  new_seg.va_size = new_size;
  new_seg.host_args_size = new_size;
  
  segments_.push_back(std::move(new_seg));
  GELOGI("[VaPool] Expand: new_seg_idx=%zu, size=%zu", segments_.size() - 1, new_size);
  return SUCCESS;
}
}  // namespace ge