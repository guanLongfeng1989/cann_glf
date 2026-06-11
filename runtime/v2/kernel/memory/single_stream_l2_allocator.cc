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
std::mutex &SingleStreamL2Allocator::RegistryLock() {
  static std::mutex lock;
  return lock;
}

std::set<SingleStreamL2Allocator *> &SingleStreamL2Allocator::Registry() {
  static std::set<SingleStreamL2Allocator *> registry;
  return registry;
}

SingleStreamL2Allocator::SingleStreamL2Allocator(TensorPlacement placement, ge::Allocator *caching_mem_allocator)
    : GertAllocator(0, placement),
      l1_allocator_(caching_mem_allocator),
      ms_block_pool_(),
      ti_allocator_(*this, ms_block_pool_) {
  free_lists_.fill({});
  RegisterAllocator();
}

SingleStreamL2Allocator::~SingleStreamL2Allocator() noexcept {
  UnregisterAllocator();
  FlushAllCaches();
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
  DrainReturnQueue();
  const size_t aligned_size = (size < (1ULL << kPageShift))
      ? (1ULL << kPageShift)
      : ((size + (1ULL << kPageShift) - 1U) & ~((1ULL << kPageShift) - 1U));
  ge::MemBlock *block = TryAllocLocal(static_cast<SpanLayerId>(aligned_size >> kPageShift));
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
  if (gert_mem_block != nullptr) {
    auto multi_stream_mem_block = static_cast<MultiStreamMemBlock *>(gert_mem_block);
    if (multi_stream_mem_block->GetCount(GetStreamId()) > 0U &&
        multi_stream_mem_block->SubCount(GetStreamId()) == 0U) {
      ge::MemBlock *mem_block = multi_stream_mem_block->GetMemBlock();
      if (mem_block != nullptr) {
        if (dynamic_cast<CachingMemAllocator *>(l1_allocator_) == nullptr) {
          BirthRecycle(multi_stream_mem_block);
          return;
        }
        {
          const std::lock_guard<std::mutex> lock(return_queue_mutex_);
          return_queue_.push_back(mem_block);
        }
        ms_block_pool_.ReleaseWrapper(multi_stream_mem_block);
      }
    }
  }
}
void SingleStreamL2Allocator::BirthRecycle(MultiStreamMemBlock *block) {
  KERNEL_TRACE_NO_CTX("[MEM]Recycle memory at stream %" PRId64 ", address %p", GetStreamId(), block->GetAddr());
  ms_block_pool_.Release(block);
}

ge::graphStatus SingleStreamL2Allocator::SetL1Allocator(ge::Allocator *allocator) {
  GE_ASSERT_NOTNULL(allocator);
  FlushAllCaches();
  l1_allocator_ = allocator;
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

void SingleStreamL2Allocator::DrainReturnQueue() {
  std::vector<ge::MemBlock *> drained;
  {
    const std::lock_guard<std::mutex> lock(return_queue_mutex_);
    drained.swap(return_queue_);
  }
  for (auto *block : drained) {
    PushLocal(block, GetLayerId(block->GetSize()));
  }
}

void SingleStreamL2Allocator::PushLocal(ge::MemBlock *block, SpanLayerId layer_id) {
  if (block == nullptr) {
    return;
  }
  if (layer_id > kMaxCachedLayer) {
    l1_allocator_->Free(block);
    return;
  }
  auto &free_list = free_lists_[layer_id];
  if (free_list.size() >= kMaxCacheSize) {
    FlushLayer(layer_id);
  }
  free_list.push_back(block);
}

ge::MemBlock *SingleStreamL2Allocator::TryAllocLocal(SpanLayerId layer_id) {
  if (layer_id > kMaxCachedLayer) {
    return nullptr;
  }
  auto &free_list = free_lists_[layer_id];
  if (free_list.empty()) {
    return nullptr;
  }
  auto *block = free_list.back();
  free_list.pop_back();
  return block;
}

void SingleStreamL2Allocator::FlushLayer(SpanLayerId layer_id) {
  if (layer_id > kMaxCachedLayer) {
    return;
  }
  auto &free_list = free_lists_[layer_id];
  for (auto *block : free_list) {
    l1_allocator_->Free(block);
  }
  free_list.clear();
}

void SingleStreamL2Allocator::FlushAllCaches() {
  DrainReturnQueue();
  for (size_t i = 1U; i <= kMaxCachedLayer; ++i) {
    FlushLayer(static_cast<SpanLayerId>(i));
  }
}

SpanLayerId SingleStreamL2Allocator::GetLayerId(size_t block_size) const {
  return static_cast<SpanLayerId>((block_size < (1ULL << kPageShift)) ? 1U : (block_size >> kPageShift));
}

void SingleStreamL2Allocator::RegisterAllocator() {
  const std::lock_guard<std::mutex> lock(RegistryLock());
  Registry().insert(this);
}

void SingleStreamL2Allocator::UnregisterAllocator() {
  const std::lock_guard<std::mutex> lock(RegistryLock());
  Registry().erase(this);
}

void SingleStreamL2Allocator::FlushAllocatorCaches(CachingMemAllocator *l1_allocator) {
  std::set<SingleStreamL2Allocator *> allocators;
  {
    const std::lock_guard<std::mutex> lock(RegistryLock());
    allocators = Registry();
  }
  for (auto *allocator : allocators) {
    if ((allocator != nullptr) && (allocator->l1_allocator_ == l1_allocator)) {
      allocator->FlushAllCaches();
    }
  }
}
}  // namespace memory
}  // namespace gert
