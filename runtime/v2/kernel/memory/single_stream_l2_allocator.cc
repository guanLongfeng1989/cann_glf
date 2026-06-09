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
}

SingleStreamL2Allocator::~SingleStreamL2Allocator() noexcept {
  ThreadCache::FlushAllocator(dynamic_cast<CachingMemAllocator *>(l1_allocator_));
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
  auto *tc = GetOrCreateThreadCache();
  const size_t aligned_size = (size < (1ULL << 16U)) ? (1ULL << 16U) : ((size + (1ULL << 16U) - 1U) & ~((1ULL << 16U) - 1U));
  const SpanLayerId layer_id = static_cast<SpanLayerId>(aligned_size >> 16U);
  ge::MemBlock *block = (tc != nullptr) ? tc->TryAlloc(layer_id) : nullptr;
  if (block == nullptr) {
    block = l1_allocator_->Malloc(size);
  }
  if (block != nullptr) {
    if (GetPlacement() == kOnDeviceHbm) {
      DeviceMemoryRecorder::SetRecorder(block->GetAddr(), static_cast<int64_t>(block->GetSize()));
    }
    auto *ms_block = ms_block_pool_.Acquire(this, block, BlockAllocType(BlockAllocType::kNorm, 0U));
    ms_block->SetOwnerThread(MultiStreamMemBlock::CurrentThreadId());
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
        const uint64_t owner_tid = multi_stream_mem_block->GetOwnerThread();
        const uint64_t current_tid = MultiStreamMemBlock::CurrentThreadId();
        auto *tc = GetOrCreateThreadCache();
        const size_t block_size = mem_block->GetSize();
        const SpanLayerId layer_id = static_cast<SpanLayerId>(
            (block_size < (1ULL << 16U)) ? 1U : (block_size >> 16U));
        if (tc == nullptr) {
          BirthRecycle(multi_stream_mem_block);
          return;
        }
        if (owner_tid == current_tid) {
          tc->Push(mem_block, layer_id);
        } else {
          auto *cma = dynamic_cast<CachingMemAllocator *>(l1_allocator_);
          ThreadCache::PushTransferToOwner(owner_tid, cma, mem_block);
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
}  // namespace memory
}  // namespace gert
