/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "exe_graph/runtime/offline_launch_context.h"

#include <limits>
#include <vector>

#include "common/checker.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "exe_graph/runtime/gert_mem_block.h"

namespace gert {
WorkspaceAddr OfflineLaunchContext::MallocWorkSpace(const size_t size) {
  GE_ASSERT_TRUE(size > 0U, "Offline launch workspace size is zero.");
  const auto additional_input_start = GetAdditionalInputStartIndex();
  GE_ASSERT_TRUE(additional_input_start >= 0);
  const int64_t allocator_index = additional_input_start + static_cast<int64_t>(AdditionalInputIndex::kWorkspaceAllocator);
  GE_ASSERT_TRUE(allocator_index >= 0);
  auto *allocator = GetInputValue<GertAllocator *>(allocator_index);
  GE_ASSERT_NOTNULL(allocator);

  const auto additional_output_start = GetAdditionalOutputStartIndex();
  GE_ASSERT_TRUE(additional_output_start >= 0);
  const int64_t workspace_output_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kWorkSpace);
  auto *memory_vec = GetOutputPointer<std::vector<GertMemBlock *>>(workspace_output_index);
  GE_ASSERT_NOTNULL(memory_vec);
  GE_ASSERT_TRUE(memory_vec->size() <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                 "Offline launch workspace index overflow.");
  const auto workspace_index = static_cast<uint32_t>(memory_vec->size());
  auto *mem_block = allocator->Malloc(size);
  GE_ASSERT_NOTNULL(mem_block);
  (void)memory_vec->emplace_back(mem_block);
  return WorkspaceAddr{workspace_index, mem_block->GetAddr()};
}

uint32_t OfflineLaunchContext::GetStreamId() const {
  const auto additional_input_start = GetAdditionalInputStartIndex();
  if (additional_input_start < 0) {
    return 0U;
  }
  const int64_t stream_index = additional_input_start + static_cast<int64_t>(AdditionalInputIndex::kStreamId);
  return GetInputValue<uint32_t>(stream_index);
}

uint32_t OfflineLaunchContext::RequestAttachedStream(const AttachStreamSyncMode sync_mode) {
  (void)sync_mode;
  const auto additional_output_start = GetAdditionalOutputStartIndex();
  GE_ASSERT_TRUE(additional_output_start >= 0);
  const int64_t streams_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kAttachedStreams);
  auto *attached_streams = GetOutputPointer<std::vector<uint32_t>>(streams_index);
  GE_ASSERT_NOTNULL(attached_streams);
  GE_ASSERT_TRUE(attached_streams->size() < static_cast<size_t>(std::numeric_limits<uint32_t>::max()),
                 "Offline launch attached stream index overflow.");
  const uint64_t stream_id =
      static_cast<uint64_t>(GetStreamId()) + static_cast<uint64_t>(attached_streams->size()) + 1U;
  GE_ASSERT_TRUE(stream_id <= std::numeric_limits<uint32_t>::max(),
                 "Offline launch attached stream id overflow.");
  (void)attached_streams->emplace_back(static_cast<uint32_t>(stream_id));
  return static_cast<uint32_t>(stream_id);
}

size_t OfflineLaunchContext::GetAttachedStreamNum() const {
  const auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    return 0U;
  }
  const int64_t streams_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kAttachedStreams);
  const auto *attached_streams = GetOutputPointer<std::vector<uint32_t>>(streams_index);
  if (attached_streams == nullptr) {
    return 0U;
  }
  return attached_streams->size();
}

uint32_t OfflineLaunchContext::GetAttachedStream(const size_t index) const {
  const auto additional_output_start = GetAdditionalOutputStartIndex();
  if (additional_output_start < 0) {
    return 0U;
  }
  const int64_t streams_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kAttachedStreams);
  const auto *attached_streams = GetOutputPointer<std::vector<uint32_t>>(streams_index);
  if ((attached_streams == nullptr) || (index >= attached_streams->size())) {
    return 0U;
  }
  return (*attached_streams)[index];
}

ge::graphStatus OfflineLaunchContext::AddLaunch(OfflineLaunchTask &&task) {
  GE_ASSERT_SUCCESS(task.GetStatus(), "Offline launch task is invalid.");
  task.SetDefaultStreamId(GetStreamId());
  const auto additional_output_start = GetAdditionalOutputStartIndex();
  GE_ASSERT_TRUE(additional_output_start >= 0);
  const int64_t tasks_index = additional_output_start + static_cast<int64_t>(AdditionalOutputIndex::kLaunchTasks);
  auto *tasks = GetOutputPointer<std::vector<OfflineLaunchTask>>(tasks_index);
  GE_ASSERT_NOTNULL(tasks);
  (void)tasks->emplace_back(std::move(task));
  return ge::GRAPH_SUCCESS;
}

}  // namespace gert
