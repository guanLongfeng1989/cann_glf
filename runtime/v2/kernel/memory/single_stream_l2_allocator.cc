/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "single_stream_l2_allocator.h"
#include "core/utils/tensor_utils.h"
#include "core/debug/kernel_tracing.h"
#include "multi_stream_mem_block_helper.h"
#include "framework/runtime/device_memory_recorder.h"

namespace gert {
namespace memory {
SingleStreamL2Allocator::SingleStreamL2Allocator(TensorPlacement placement, ge::Allocator *caching_mem_allocator)
    : GertAllocator(0, placement),
      l1_allocator_(caching_mem_allocator),
      ms_block_pool_(),
      ti_allocator_(*this, ms_block_pool_) {
  cached_blocks_.fill({});
  RegisterAllocator();
}

SingleStreamL2Allocator::~SingleStreamL2Allocator() noexcept {
  FlushCachedBlocks();
  UnregisterAllocator();
  auto free_set = ms_block_pool_.GetFreeSet();
  auto all_blocks = ms_block_pool_.GetAll();
  for (auto block : all_blocks) {
    if (free_set.count(block) > 0U) {
      continue;
    }
    try {
      BirthRecycle(block);
    } catch (const std::exception &ex) {
      GELOGE(ge::FAILED, "BirthRecycle has exception %s", ex.what());
    }
  }
}

GertTensorData SingleStreamL2Allocator::MallocTensorData(size_t size) {
  return TensorUtils::ToGertTensorData(dynamic_cast<MultiStreamMemBlock *>(Malloc(size)), GetPlacement(),
                                       GetStreamId());
}

GertMemBlock *SingleStreamL2Allocator::Malloc(size_t size) {
  GE_ASSERT_NOTNULL(l1_allocator_);
  const SpanLayerId layer_id = GetLayerId(size);
  ge::MemBlock *block = (GetCachingMemAllocator() != nullptr) ? TryAllocFromCache(layer_id) : nullptr;
  if (block == nullptr) {
    block = l1_allocator_->Malloc(size);
  }
  if (block != nullptr) {
    if (GetPlacement() == kOnDeviceHbm) {
      DeviceMemoryRecorder::SetRecorder(block->GetAddr(), static_cast<int64_t>(block->GetSize()));
    }
    auto *ms_block = ms_block_pool_.Acquire(this, block, BlockAllocType(BlockAllocType::kNorm, 0U));
    return ms_block;
  }
  return nullptr;
}

void SingleStreamL2Allocator::Free(GertMemBlock *gert_mem_block) {
  if (gert_mem_block == nullptr) {
    return;
  }
  auto *multi_stream_mem_block = static_cast<MultiStreamMemBlock *>(gert_mem_block);
  if ((multi_stream_mem_block->GetCount(GetStreamId()) == 0U) ||
      (multi_stream_mem_block->SubCount(GetStreamId()) != 0U)) {
    return;
  }
  ge::MemBlock *mem_block = multi_stream_mem_block->GetMemBlock();
  if (mem_block == nullptr) {
    return;
  }
  if (GetCachingMemAllocator() == nullptr) {
    BirthRecycle(multi_stream_mem_block);
    return;
  }
  PushReturnedBlock(mem_block);
  ms_block_pool_.ReleaseWrapper(multi_stream_mem_block);
}

CachingMemAllocator *SingleStreamL2Allocator::GetCachingMemAllocator() const {
  return dynamic_cast<CachingMemAllocator *>(l1_allocator_);
}

SpanLayerId SingleStreamL2Allocator::GetLayerId(size_t size) const {
  const size_t aligned_size = (size < (1ULL << kPageShift))
      ? (1ULL << kPageShift)
      : ((size + (1ULL << kPageShift) - 1U) & ~((1ULL << kPageShift) - 1U));
  return static_cast<SpanLayerId>(aligned_size >> kPageShift);
}

void SingleStreamL2Allocator::DrainReturnedBlocksLocked() {
  auto *cma = GetCachingMemAllocator();
  for (auto *block : returned_blocks_) {
    if (block == nullptr) {
      continue;
    }
    const SpanLayerId layer_id = GetLayerId(block->GetSize());
    if (layer_id > kMaxCachedLayer) {
      if (cma != nullptr) {
        cma->FreeToPool(block);
      }
      continue;
    }
    auto &blocks = cached_blocks_[layer_id];
    if (blocks.size() >= kMaxCacheSize) {
      if (cma != nullptr) {
        FlushLayerLocked(layer_id, *cma);
      } else {
        blocks.clear();
      }
    }
    blocks.push_back(block);
  }
  returned_blocks_.clear();
}

ge::MemBlock *SingleStreamL2Allocator::TryAllocFromCache(SpanLayerId layer_id) {
  const std::lock_guard<std::mutex> lock(cache_mutex_);
  DrainReturnedBlocksLocked();
  if (layer_id > kMaxCachedLayer) {
    return nullptr;
  }
  auto &blocks = cached_blocks_[layer_id];
  if (blocks.empty()) {
    return nullptr;
  }
  auto *block = blocks.back();
  blocks.pop_back();
  return block;
}

void SingleStreamL2Allocator::PushReturnedBlock(ge::MemBlock *block) {
  if (block == nullptr) {
    return;
  }
  const std::lock_guard<std::mutex> lock(cache_mutex_);
  returned_blocks_.push_back(block);
}

void SingleStreamL2Allocator::FlushLayerLocked(SpanLayerId layer_id, CachingMemAllocator &l1_allocator) {
  auto &blocks = cached_blocks_[layer_id];
  for (auto *block : blocks) {
    l1_allocator.FreeToPool(block);
  }
  blocks.clear();
}

void SingleStreamL2Allocator::FlushCachedBlocks() {
  auto *cma = GetCachingMemAllocator();
  if (cma == nullptr) {
    return;
  }
  const std::lock_guard<std::mutex> lock(cache_mutex_);
  DrainReturnedBlocksLocked();
  for (size_t i = 1U; i <= kMaxCachedLayer; ++i) {
    if (!cached_blocks_[i].empty()) {
      FlushLayerLocked(static_cast<SpanLayerId>(i), *cma);
    }
  }
}

std::mutex &SingleStreamL2Allocator::RegistryMutex() {
  static std::mutex mutex;
  return mutex;
}

std::set<SingleStreamL2Allocator *> &SingleStreamL2Allocator::Registry() {
  static std::set<SingleStreamL2Allocator *> allocators;
  return allocators;
}

void SingleStreamL2Allocator::RegisterAllocator() {
  if (GetCachingMemAllocator() == nullptr) {
    return;
  }
  const std::lock_guard<std::mutex> lock(RegistryMutex());
  Registry().insert(this);
}

void SingleStreamL2Allocator::UnregisterAllocator() {
  const std::lock_guard<std::mutex> lock(RegistryMutex());
  Registry().erase(this);
}

void SingleStreamL2Allocator::FlushAllocatorCaches(CachingMemAllocator *l1_allocator) {
  if (l1_allocator == nullptr) {
    return;
  }
  std::vector<SingleStreamL2Allocator *> allocators;
  {
    const std::lock_guard<std::mutex> lock(RegistryMutex());
    for (auto *allocator : Registry()) {
      if ((allocator != nullptr) && (allocator->GetCachingMemAllocator() == l1_allocator)) {
        allocators.emplace_back(allocator);
      }
    }
  }
  for (auto *allocator : allocators) {
    allocator->FlushCachedBlocks();
  }
}

void SingleStreamL2Allocator::BirthRecycle(MultiStreamMemBlock *block) {
  KERNEL_TRACE_NO_CTX("[MEM]Recycle memory at stream %" PRId64 ", address %p", GetStreamId(), block->GetAddr());
  ms_block_pool_.Release(block);
}

ge::graphStatus SingleStreamL2Allocator::SetL1Allocator(ge::Allocator *allocator) {
  GE_ASSERT_NOTNULL(allocator);
  UnregisterAllocator();
  FlushCachedBlocks();
  l1_allocator_ = allocator;
  RegisterAllocator();
  return ge::GRAPH_SUCCESS;
}

ge::Allocator *SingleStreamL2Allocator::GetL1Allocator() {
  return l1_allocator_;
}
ge::graphStatus SingleStreamL2Allocator::FreeAt(int64_t stream_id, GertMemBlock *block) {
  GE_ASSERT_TRUE(stream_id == GetStreamId());
  Free(block);
  return ge::GRAPH_SUCCESS;
}
int64_t SingleStreamL2Allocator::GetStreamNum() {
  return 1;
}

TensorData SingleStreamL2Allocator::MallocTensorDataFromL1(size_t size) {
  GE_ASSERT_NOTNULL(l1_allocator_);
  return TensorUtils::ToTensorData(l1_allocator_->Malloc(size), size, GetPlacement());
}

ge::graphStatus SingleStreamL2Allocator::ShareFromTensorData(const TensorData &td, GertTensorData &gtd) {
  return ti_allocator_.ShareFromTensorData(td, gtd);
}
}  // namespace memory
}  // namespace gert
