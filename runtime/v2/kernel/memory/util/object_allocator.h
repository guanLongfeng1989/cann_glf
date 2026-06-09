/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef HBE3027D7_9FBA_4069_867F_47C2F2822015
#define HBE3027D7_9FBA_4069_867F_47C2F2822015

#include <new>
#include <mutex>
#include "kernel/memory/util/link.h"
#include "common/checker.h"

namespace gert {
template<typename T>
class ObjectAllocator {
 public:
  explicit ObjectAllocator(size_t capacity) {
    for (size_t i = 0; i < capacity; i++) {
      auto elem = new(std::nothrow) Element();
      if (elem != nullptr) {
        elems.push_back(elem->node);
      }
    }
  }

  virtual ~ObjectAllocator() {
    while (!elems.empty()) {
      auto elem = elems.pop_front();
      if (elem != nullptr) {
        delete reinterpret_cast<Element *>(elem);
      }
    }
  }

  T *AllocMem() {
    const std::lock_guard<std::mutex> lock(spinlock_);
    Element *elem = reinterpret_cast<Element *>(elems.pop_front());
    if (!elem) {
      elem = new (std::nothrow) Element();
      GE_ASSERT_NOTNULL(elem);
    }
    return reinterpret_cast<T *>(elem->buff);
  }

  void FreeMem(T &elem) {
    const std::lock_guard<std::mutex> lock(spinlock_);
    elems.push_front(*(reinterpret_cast<ElemNode *>(&elem)));
  }

  template <class... Args>
  T *New(Args &&... args) {
    return new (AllocMem()) T(std::forward<Args>(args)...);
  }

  T *Alloc() {
    const std::lock_guard<std::mutex> lock(spinlock_);
    auto elem = elems.pop_front();
    if (elem != nullptr) {
      return reinterpret_cast<T *>(elem);
    }
    return reinterpret_cast<T *>(new(std::nothrow) Element());
  }

  void Free(T &elem) {
    elem.~T();
    FreeMem(elem);
  }

  size_t GetAvailableSize() const {
    const std::lock_guard<std::mutex> lock(spinlock_);
    return elems.size();
  }

 private:
  struct ElemNode : LinkNode<ElemNode> {
  };

  union Element {
    Element() {}
    ElemNode node;
    uint8_t buff[sizeof(T)];
  };

 private:
  mutable std::mutex spinlock_;
  Link<ElemNode> elems;
};
}

#endif
