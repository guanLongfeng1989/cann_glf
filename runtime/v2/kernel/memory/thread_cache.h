/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_THREAD_CACHE_H_
#define GE_RUNTIME_THREAD_CACHE_H_

#include <array>
#include <vector>
#include <mutex>
#include <thread>
#include <algorithm>
#include <set>
#include "caching_mem_allocator.h"
#include "kernel/memory/span/span_layer_id.h"

namespace gert {
namespace memory {

constexpr size_t kMaxCachedLayer = 64U;
constexpr size_t kMaxCacheSize = 8U;

class ThreadCache {
 public:
  explicit ThreadCache(CachingMemAllocator *l1_allocator)
      : l1_allocator_(l1_allocator),
        scalable_allocator_(l1_allocator != nullptr ? l1_allocator->GetScalableAllocator() : nullptr),
        owner_thread_id_(CurrentThreadId()) {
    free_lists_.fill({});
    RegisterGlobal(this);
  }

  ~ThreadCache() {
    UnregisterGlobal(this);
    FlushAll();
  }

  ThreadCache(const ThreadCache &) = delete;
  ThreadCache &operator=(const ThreadCache &) = delete;

  bool IsForAllocator(CachingMemAllocator *l1_allocator) const {
    return l1_allocator_ == l1_allocator;
  }

  ge::MemBlock *TryAlloc(SpanLayerId layer_id) {
    DrainTransferQueue();
    if (layer_id > kMaxCachedLayer) {
      return nullptr;
    }
    const std::lock_guard<std::mutex> lock(free_lists_mutex_);
    auto &fl = free_lists_[layer_id];
    if (fl.empty()) {
      return nullptr;
    }
    auto block = fl.back();
    fl.pop_back();
    return block;
  }

  void Push(ge::MemBlock *block, SpanLayerId layer_id) {
    if (l1_allocator_ == nullptr) {
      return;
    }
    if (layer_id > kMaxCachedLayer) {
      l1_allocator_->FreeToPool(block);
      return;
    }
    const std::lock_guard<std::mutex> lock(free_lists_mutex_);
    auto &fl = free_lists_[layer_id];
    if (fl.size() >= kMaxCacheSize) {
      FlushLayer(layer_id);
    }
    fl.push_back(block);
  }

  void PushTransfer(ge::MemBlock *block) {
    const std::lock_guard<std::mutex> lock(transfer_spinlock_);
    transfer_queue_.push_back(block);
  }

  static void PushTransferToOwner(uint64_t owner_thread_id, CachingMemAllocator *l1_allocator, ge::MemBlock *block) {
    if ((l1_allocator == nullptr) || (block == nullptr)) {
      return;
    }
    const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
    for (auto *tc : GlobalRegistry()) {
      if ((tc != nullptr) && (tc->owner_thread_id_ == owner_thread_id) && (tc->l1_allocator_ == l1_allocator)) {
        tc->PushTransfer(block);
        return;
      }
    }
    l1_allocator->FreeToPool(block);
  }

  void DrainTransferQueue() {
    std::vector<ge::MemBlock *> drained;
    {
      const std::lock_guard<std::mutex> lock(transfer_spinlock_);
      if (transfer_queue_.empty()) {
        return;
      }
      drained.swap(transfer_queue_);
    }
    if (l1_allocator_ == nullptr) {
      return;
    }
    for (auto *block : drained) {
      const size_t block_size = block->GetSize();
      const SpanLayerId page_len = static_cast<SpanLayerId>(
          (block_size < (1ULL << kPageShift)) ? 1U : (block_size >> kPageShift));
      Push(block, page_len);
    }
  }

  void FlushAll() {
    DrainTransferQueue();
    const std::lock_guard<std::mutex> lock(free_lists_mutex_);
    for (size_t i = 1U; i <= kMaxCachedLayer; ++i) {
      if (!free_lists_[i].empty()) {
        FlushLayer(i);
      }
    }
  }

  void Disable() {
    FlushAll();
    l1_allocator_ = nullptr;
  }

  static void FlushAllGlobal() {
    std::set<ThreadCache *> caches;
    {
      const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
      caches = GlobalRegistry();
    }
    for (auto *tc : caches) {
      tc->Disable();
    }
  }

  static void FlushAllocator(CachingMemAllocator *l1_allocator) {
    std::set<ThreadCache *> caches;
    {
      const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
      caches = GlobalRegistry();
    }
    for (auto *tc : caches) {
      if ((tc != nullptr) && (tc->l1_allocator_ == l1_allocator)) {
        tc->Disable();
      }
    }
  }

  static void FlushAllocatorCaches(CachingMemAllocator *l1_allocator) {
    std::set<ThreadCache *> caches;
    {
      const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
      caches = GlobalRegistry();
    }
    for (auto *tc : caches) {
      if ((tc != nullptr) && (tc->l1_allocator_ == l1_allocator)) {
        tc->FlushAll();
      }
    }
  }

 private:
  static constexpr size_t kPageShift = 16U;

  void FlushLayer(SpanLayerId layer_id) {
    if (l1_allocator_ == nullptr) {
      free_lists_[layer_id].clear();
      return;
    }
    auto &fl = free_lists_[layer_id];
    for (auto *block : fl) {
      l1_allocator_->FreeToPool(block);
    }
    fl.clear();
  }

  static std::mutex &GlobalRegistryLock() {
    static std::mutex lock;
    return lock;
  }

  static std::set<ThreadCache *> &GlobalRegistry() {
    static std::set<ThreadCache *> registry;
    return registry;
  }

  static uint64_t CurrentThreadId() {
    return static_cast<uint64_t>(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  }

  static void RegisterGlobal(ThreadCache *tc) {
    const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
    GlobalRegistry().insert(tc);
  }

  static void UnregisterGlobal(ThreadCache *tc) {
    const std::lock_guard<std::mutex> lock(GlobalRegistryLock());
    GlobalRegistry().erase(tc);
  }

  CachingMemAllocator *l1_allocator_;
  ScalableAllocator *scalable_allocator_;
  uint64_t owner_thread_id_;
  std::mutex free_lists_mutex_;
  std::array<std::vector<ge::MemBlock *>, kMaxCachedLayer + 1U> free_lists_;
  std::mutex transfer_spinlock_;
  std::vector<ge::MemBlock *> transfer_queue_;
};

}  // namespace memory
}  // namespace gert

#endif  // GE_RUNTIME_THREAD_CACHE_H_
