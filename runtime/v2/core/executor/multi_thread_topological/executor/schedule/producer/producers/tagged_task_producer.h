/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_RUNTIME_V2_TAGGED_TASK_PRODUCER_H
#define AIR_CXX_RUNTIME_V2_TAGGED_TASK_PRODUCER_H

#include <queue>
#include "core/executor/multi_thread_topological/executor/schedule/producer/task_producer.h"
#include "core/executor/multi_thread_topological/executor/schedule/producer/producers/kernel_tags/kernel_tags.h"
#include "core/executor/multi_thread_topological/executor/schedule/task/exec_task.h"
#include "core/executor/multi_thread_topological/executor/schedule/task/task_allocator.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "common/checker.h"

namespace gert {
class TaggedTaskProducer : public TaskProducer {
 public:
  TaskPackage Produce() override {
    return std::move(tasks_);
  }

  ge::Status Recycle(TaskPackage &package) override {
    while (auto task = package.pop_front()) {
      if (task) {
        auto ret = DoRecycleTask(*task);
        if (ret != ge::SUCCESS) {
          GE_ASSERT_SUCCESS(FreeAllTask(package));
          return ret;
        }
      }
    }
    return ge::SUCCESS;
  }

  ge::Status EndUp() override {
    return ge::SUCCESS;
  }

 private:
  virtual ge::Status DoRecycleTask(ExecTask &) = 0;

 protected:
  void ResetLogicalThreadAssignment(size_t thread_num) {
    thread_num_ = thread_num;
    next_normal_thread_id_ = GetNormalLogicalThreadStart();
  }

  size_t AssignLogicalThreadIdByType(ExecTask &task) {
    const auto logical_thread_id = GetLogicalThreadIdByType(task.GetType());
    task.SetLogicalThreadId(logical_thread_id);
    return logical_thread_id;
  }

 private:
  size_t GetNormalLogicalThreadStart() const {
    return thread_num_ > 3U ? 3U : (thread_num_ > 2U ? 2U : 1U);
  }

  size_t GetLogicalThreadIdByType(ExecTaskType type) {
    if (type == ExecTaskType::MEMORY) {
      return 0U;
    }
    if ((type == ExecTaskType::LAUNCH) && (thread_num_ > 2U)) {
      return 1U;
    }
    if ((type == ExecTaskType::FREE) && (thread_num_ > 3U)) {
      return 2U;
    }
    const auto normal_thread_start = GetNormalLogicalThreadStart();
    if (thread_num_ <= normal_thread_start) {
      return normal_thread_start - 1U;
    }
    const auto logical_thread_id = next_normal_thread_id_;
    next_normal_thread_id_++;
    if (next_normal_thread_id_ >= thread_num_) {
      next_normal_thread_id_ = normal_thread_start;
    }
    return logical_thread_id;
  }

 protected:
  TaskPackage tasks_;
  KernelTags tags_;
  size_t thread_num_{0U};
  size_t next_normal_thread_id_{1U};
};
}  // namespace gert
#endif // AIR_CXX_RUNTIME_V2_TAGGED_TASK_PRODUCER_H
