/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "exec_task.h"
#include "core/execution_data.h"
#include "exe_graph/runtime/extended_kernel_context.h"
#include "common/checker.h"
#include "core/executor_error_code.h"
#include "core/builder/node_types.h"
#include "core/executor/multi_thread_topological/executor/schedule/scheduler/task_scheduler.h"
#include "core/priority_queue.h"
namespace gert {
namespace {
bool IsMixedLaunchMemoryKernel(const Node *kernel) {
  const auto extend_context = reinterpret_cast<const ExtendedKernelContext *>(&kernel->context);
  const auto node_type = extend_context->GetKernelType();
  // 这些 kernel 仍运行在 memory worker 上，但会同时访问内存并提交异步 stream 任务。
  return (node_type != nullptr) && IsMixedLaunchMemoryNode(node_type);
}
}  // namespace
ExecTask::ExecTask(size_t task_id, ExecTaskType type, Node *kernel) : task_id_(task_id), type_(type) {
  task_node_list_.reserve(10U);
  task_node_list_.emplace_back(kernel);
  UpdateNeedWaitLaunchSubmittedBeforeExecute(kernel);
  indegree_ = 0;
}

void ExecTask::Dump() const {
  auto first_node = task_node_list_.front();
  auto extend = reinterpret_cast<const ExtendedKernelContext *>(&first_node->context);
  GELOGI("task_id: %ld, op node name: %s, type: %s\n", task_id_, extend->GetNodeName(), ExecTaskType_ToString(type_));
  for (auto &node : task_node_list_) {
    auto kernel_context = reinterpret_cast<const ExtendedKernelContext *>(&node->context);
    GELOGI("kernel name: %s [%ld] ", kernel_context->GetKernelType(), node->node_id);
  }
}

ge::graphStatus ExecTask::GetKernelRet() const {
  return kernel_ret_;
}

void ExecTask::SetIsGenWatcher(bool flag) {
  GELOGD("node %s set is gen watcher %zu",
         reinterpret_cast<const ExtendedKernelContext *>(&task_node_list_[0]->context)->GetKernelName(), flag);
  is_gen_watcher_ = flag;
}

void ExecTask::SetIsGenWatcherBackup(bool flag) {
  GELOGD("node %s set is gen watcher backup %zu",
         reinterpret_cast<const ExtendedKernelContext *>(&task_node_list_[0]->context)->GetKernelName(), flag);
  is_gen_watcher_ = flag;
  is_gen_watcher_backup_ = flag;
}

void ExecTask::SubIndegree() {
  while (true) {
    int64_t current = indegree_.load(std::memory_order_relaxed);
    if (current <= 0) {
      break;
    }
    if (indegree_.compare_exchange_weak(current, current - 1, std::memory_order_relaxed)) {
      GELOGD("task %zu %s indegree %lld has -1", task_id_,
             reinterpret_cast<const ExtendedKernelContext *>(&task_node_list_[0]->context)->GetKernelName(), current);
      break;
    }
  }
}

bool ExecTask::IsReady() const {
  auto current = indegree_.load(std::memory_order_relaxed);
  return current == 0U;
}

void ExecTask::SetType(ExecTaskType type) {
  type_ = type;
  if (type_ == ExecTaskType::LAUNCH) {
    need_wait_launch_submitted_before_execute_ = false;
  }
}

void ExecTask::UpdateNeedWaitLaunchSubmittedBeforeExecute(const Node *node) {
  if ((type_ != ExecTaskType::LAUNCH) && !need_wait_launch_submitted_before_execute_) {
    need_wait_launch_submitted_before_execute_ = IsMixedLaunchMemoryKernel(node);
  }
}

ge::Status ExecTask::WaitLaunchSubmittedBeforeExecute() const {
  if (!need_wait_launch_submitted_before_execute_) {
    return ge::SUCCESS;
  }
  if ((scheduler_ == nullptr) || (launch_submitted_waterline_ == 0U)) {
    return ge::SUCCESS;
  }
  // 避免内存-Launch 混合 kernel 与同批次尚未进入 stream 的 Launch 任务发生时序竞争。
  return scheduler_->WaitLaunchSubmitted(launch_submitted_waterline_);
}

ge::Status ExecTask::Execute() {
  // 将当前调度器和水位线暴露给 kernel 执行过程中访问到的内存分配器。
  TaskScheduler::SetCurrentScheduler(scheduler_);
  TaskScheduler::SetCurrentLaunchSubmittedWaterline(launch_submitted_waterline_);
  if (WaitLaunchSubmittedBeforeExecute() != ge::SUCCESS) {
    TaskScheduler::SetCurrentScheduler(nullptr);
    TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
    return ge::FAILED;
  }
  bool launch_submitted = false;
  for (auto &node : task_node_list_) {
    while (true) {
      if ((force_quit_ != nullptr) && *force_quit_) {
        GELOGD("kernel %s is forced quit",
               reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName());
        indegree_.store(indegree_backup_);
        TaskScheduler::SetCurrentScheduler(nullptr);
        TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
        return ge::FAILED;
      }
      if (IsReady()) {
        break;
      }
    }
    kernel_ret_ = node->func(&node->context);
    if ((type_ == ExecTaskType::LAUNCH) && !launch_submitted && (scheduler_ != nullptr)) {
      // Launch kernel 返回时异步任务已提交到 stream，后续内存回收可以将其纳入同步范围。
      scheduler_->OnLaunchTaskSubmitted();
      launch_submitted = true;
    }
    indegree_.store(indegree_backup_);
    if ((kernel_ret_ != kStatusSuccess) && (kernel_ret_ != ge::END_OF_SEQUENCE)) {
      GELOGE(ge::FAILED, "kernel exec failed, kernel name: %s, kernel type: %s",
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName(),
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelType());
      TaskScheduler::SetCurrentScheduler(nullptr);
      TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
      return ge::FAILED;
    }
    for (auto watcher_task : watcher_tasks_) {
      watcher_task->SubIndegree();
    }
  }
  TaskScheduler::SetCurrentScheduler(nullptr);
  TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
  return ge::SUCCESS;
}

ge::Status ExecTask::Execute(int sub_graph_type, ExecutorSubscriber *es) {
  // 将当前调度器和水位线暴露给 kernel 执行过程中访问到的内存分配器。
  TaskScheduler::SetCurrentScheduler(scheduler_);
  TaskScheduler::SetCurrentLaunchSubmittedWaterline(launch_submitted_waterline_);
  if (WaitLaunchSubmittedBeforeExecute() != ge::SUCCESS) {
    TaskScheduler::SetCurrentScheduler(nullptr);
    TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
    return ge::FAILED;
  }
  bool launch_submitted = false;
  for (auto &node : task_node_list_) {
    while (true) {
      if ((force_quit_ != nullptr) && *force_quit_) {
        GELOGD("kernel %s is forced quit",
               reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName());
        indegree_.store(indegree_backup_);
        TaskScheduler::SetCurrentScheduler(nullptr);
        TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
        return ge::FAILED;
      }
      if (IsReady()) {
        break;
      }
    }
    es->callback(sub_graph_type, es->arg, kExecuteStart, node, kStatusSuccess);
    kernel_ret_ = node->func(&node->context);
    if ((type_ == ExecTaskType::LAUNCH) && !launch_submitted && (scheduler_ != nullptr)) {
      // Launch kernel 返回时异步任务已提交到 stream，后续内存回收可以将其纳入同步范围。
      scheduler_->OnLaunchTaskSubmitted();
      launch_submitted = true;
    }
    es->callback(sub_graph_type, es->arg, kExecuteEnd, node, kernel_ret_);
    indegree_.store(indegree_backup_);
    if ((kernel_ret_ != kStatusSuccess) && (kernel_ret_ != ge::END_OF_SEQUENCE)) {
      GELOGE(ge::FAILED, "kernel exec failed, kernel name: %s, kernel type: %s",
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelName(),
             reinterpret_cast<const ExtendedKernelContext *>(&node->context)->GetKernelType());
      TaskScheduler::SetCurrentScheduler(nullptr);
      TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
      return ge::FAILED;
    }
    for (auto watcher_task : watcher_tasks_) {
      watcher_task->SubIndegree();
    }
  }
  TaskScheduler::SetCurrentScheduler(nullptr);
  TaskScheduler::SetCurrentLaunchSubmittedWaterline(0U);
  return ge::SUCCESS;
}

void ExecTask::AddKernel(Node *kernel) {
  task_node_list_.emplace_back(kernel);
  UpdateNeedWaitLaunchSubmittedBeforeExecute(kernel);
  priority_ = reinterpret_cast<PriorityQueueElementHead *>(kernel)->priority;
}

ExecTask::~ExecTask() {}

const char *ExecTaskType_ToString(ExecTaskType type) {
  switch (type) {
    case ExecTaskType::NORMAL:
      return "normal";
    case ExecTaskType::MEMORY:
      return "memory";
    case ExecTaskType::LAUNCH:
      return "launch";
    default:
      break;
  }
  return "unknown";
}
}  // namespace gert
