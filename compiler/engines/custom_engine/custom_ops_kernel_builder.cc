/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "engines/custom_engine/custom_ops_kernel_builder.h"
#include <cinttypes>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>
#include "framework/common/ge_inner_error_codes.h"
#include "framework/common/debug/ge_log.h"
#include "framework/omg/omg_inner_types.h"
#include "register/ops_kernel_builder_registry.h"
#include "common/ge_common/ge_types.h"
#include "common/checker.h"
#include "graph/utils/tensor_utils.h"
#include "graph/utils/tensor_utils_ex.h"
#include "graph/utils/type_utils.h"
#include "graph/utils/node_utils.h"
#include "common/opskernel/ops_kernel_info_types.h"
#include "exe_graph/lowering/kernel_run_context_builder.h"
#include "exe_graph/runtime/eager_op_execution_context.h"
#include "exe_graph/runtime/gert_mem_allocator.h"
#include "exe_graph/runtime/gert_mem_block.h"
#include "exe_graph/runtime/gert_tensor_data.h"
#include "exe_graph/runtime/offline_launch_context.h"
#include "exe_graph/runtime/offline_launch_task.h"
#include "exe_graph/runtime/storage_shape.h"
#include "graph/buffer.h"
#include "graph/custom_op.h"
#include "graph/custom_op_factory.h"
#include "graph/debug/ge_attr_define.h"
#include "graph/ge_context.h"
#include "graph/op_kernel_bin.h"
#include "graph/utils/args_format_desc_utils.h"
#include "graph/utils/attr_utils.h"
#include "graph/utils/math_util.h"
#include "graph_metadef/graph/debug/ge_util.h"

namespace ge {
namespace {
// A5上没有sqe的限制，此处后续要打开限制
constexpr uint32_t kMaxCustomOpSqeNum = 5;
constexpr uint32_t kKernelArgSlotSize = sizeof(uint64_t);
constexpr const char_t *kCustomOmcAppendWs = "_custom_omc_append_ws";
constexpr const char_t *kAppendWs = "_append_ws";
constexpr const char_t *kCustomLaunchPrefix = "_custom_launch_";
constexpr const char_t *kDefaultCustomKernelMagic = "RT_DEV_BINARY_MAGIC_ELF_AIVEC";
constexpr size_t kWorkspaceAlignment = 512U;

bool IsMobileSocVersion(const std::string &soc_version) {
  return (soc_version == "KirinX90") || (soc_version == "Kirin9030");
}

void GetStorageShape(const GeTensorDesc &tensor_desc, gert::StorageShape &storage_shape) {
  const auto &storage_dims = tensor_desc.GetShape().GetDims();
  for (const auto &dim : storage_dims) {
    (void)storage_shape.MutableStorageShape().AppendDim(dim);
  }
  const auto &origin_dims = tensor_desc.GetOriginShape().GetDims();
  for (const auto &dim : origin_dims) {
    (void)storage_shape.MutableOriginShape().AppendDim(dim);
  }
}

std::vector<void *> GetHoldersRawPtr(const std::vector<std::unique_ptr<uint8_t[]>> &holders) {
  std::vector<void *> holder_raw_ptr;
  holder_raw_ptr.reserve(holders.size());
  for (const auto &holder : holders) {
    (void)holder_raw_ptr.emplace_back(holder.get());
  }
  return holder_raw_ptr;
}

Status CheckStaticShape(const OpDescPtr &op_desc) {
  for (uint32_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
    const auto &input_desc = op_desc->GetInputDesc(i);
    GE_ASSERT_TRUE(!input_desc.GetShape().IsUnknownShape(),
                   "Custom op %s(%s) input[%u] is unknown shape, not supported.", op_desc->GetNamePtr(),
                   op_desc->GetTypePtr(), i);
  }
  for (uint32_t i = 0U; i < op_desc->GetAllOutputsDescSize(); ++i) {
    const auto &output_desc = op_desc->GetOutputDesc(i);
    GE_ASSERT_TRUE(!output_desc.GetShape().IsUnknownShape(),
                   "Custom op %s(%s) output[%u] is unknown shape, not supported.", op_desc->GetNamePtr(),
                   op_desc->GetTypePtr(), i);
  }
  return SUCCESS;
}

Status BuildTensorHolder(const GeTensorDesc &tensor_desc, void *const address,
                         std::unique_ptr<uint8_t[]> &tensor_holder) {
  gert::StorageShape storage_shape;
  GetStorageShape(tensor_desc, storage_shape);
  tensor_holder = ComGraphMakeUnique<uint8_t[]>(sizeof(gert::Tensor));
  GE_ASSERT_NOTNULL(tensor_holder, "Create eager context tensor holder failed.");
  new (tensor_holder.get()) gert::Tensor(storage_shape, {tensor_desc.GetOriginFormat(), tensor_desc.GetFormat(), {}},
                                         gert::kOnDeviceHbm, tensor_desc.GetDataType(), address);
  return SUCCESS;
}

void *GetLogicAddr(const uint8_t *const base, const int64_t offset) {
  return ValueToPtr(PtrToValue(base) + static_cast<uint64_t>(offset));
}

Status SizeToInt64(const size_t size, int64_t &value) {
  GE_ASSERT_TRUE(size <= static_cast<size_t>(std::numeric_limits<int64_t>::max()), "Size %zu overflow int64.", size);
  value = static_cast<int64_t>(size);
  return SUCCESS;
}

Status AlignWorkspaceSize(const size_t size, int64_t &aligned_size) {
  size_t aligned = size;
  GE_ASSERT_TRUE(!RoundUpOverflow(size, kWorkspaceAlignment, aligned), "Workspace size %zu align overflow.", size);
  return SizeToInt64(aligned, aligned_size);
}

Status GetInputLogicAddr(const OpDescPtr &op_desc, const RunContext &context, const uint32_t index,
                         const bool is_const_input, const int64_t input_offset, void *&address) {
  if (is_const_input) {
    GE_ASSERT_NOTNULL(context.weightMemBase, "Custom op %s(%s) weightMemBase is null.", op_desc->GetNamePtr(),
                      op_desc->GetTypePtr());
    int64_t weight_offset = 0;
    const auto &input_desc = op_desc->GetInputDesc(index);
    GE_ASSERT_SUCCESS(TensorUtils::GetDataOffset(input_desc, weight_offset),
                      "Get weight offset failed for custom op %s(%s) input[%u].", op_desc->GetNamePtr(),
                      op_desc->GetTypePtr(), index);
    GE_ASSERT_TRUE(weight_offset >= 0, "Tensor offset %ld is invalid.", weight_offset);
    address = GetLogicAddr(context.weightMemBase, weight_offset);
    return SUCCESS;
  }
  GE_ASSERT_NOTNULL(context.dataMemBase, "Custom op %s(%s) dataMemBase is null.", op_desc->GetNamePtr(),
                    op_desc->GetTypePtr());
  GE_ASSERT_TRUE(input_offset >= 0, "Tensor offset %ld is invalid.", input_offset);
  address = GetLogicAddr(context.dataMemBase, input_offset);
  return SUCCESS;
}

Status ConstructInputTensors(const OpDescPtr &op_desc, const RunContext &context,
                             std::vector<std::unique_ptr<uint8_t[]>> &inputs) {
  const auto input_offsets = op_desc->GetInputOffset();
  const auto is_input_const = op_desc->GetIsInputConst();
  for (uint32_t i = 0U; i < op_desc->GetAllInputsSize(); ++i) {
    const bool is_const_input = (is_input_const.size() > i) && is_input_const[i];
    GE_ASSERT_TRUE(is_const_input || (input_offsets.size() > i),
                   "Custom op %s(%s) input offset size %zu is less than input index %u.", op_desc->GetNamePtr(),
                   op_desc->GetTypePtr(), input_offsets.size(), i);
    const int64_t offset = is_const_input ? 0 : input_offsets[i];
    std::unique_ptr<uint8_t[]> tensor_holder;
    void *address = nullptr;
    GE_ASSERT_SUCCESS(GetInputLogicAddr(op_desc, context, i, is_const_input, offset, address));
    GE_ASSERT_SUCCESS(BuildTensorHolder(op_desc->GetInputDesc(i), address, tensor_holder));
    (void)inputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

Status ConstructOutputTensors(const OpDescPtr &op_desc, const RunContext &context,
                              std::vector<std::unique_ptr<uint8_t[]>> &outputs) {
  GE_ASSERT_NOTNULL(context.dataMemBase, "Custom op %s(%s) dataMemBase is null.", op_desc->GetNamePtr(),
                    op_desc->GetTypePtr());
  const auto output_offsets = op_desc->GetOutputOffset();
  GE_ASSERT_TRUE(output_offsets.size() >= op_desc->GetAllOutputsDescSize(),
                 "Custom op %s(%s) output offset size %zu is less than output size %u.", op_desc->GetNamePtr(),
                 op_desc->GetTypePtr(), output_offsets.size(), op_desc->GetAllOutputsDescSize());
  for (uint32_t i = 0U; i < op_desc->GetAllOutputsDescSize(); ++i) {
    const int64_t offset = output_offsets[i];
    GE_ASSERT_TRUE(offset >= 0, "Tensor offset %ld is invalid.", offset);
    std::unique_ptr<uint8_t[]> tensor_holder;
    GE_ASSERT_SUCCESS(
        BuildTensorHolder(op_desc->GetOutputDesc(i), GetLogicAddr(context.dataMemBase, offset), tensor_holder));
    (void)outputs.emplace_back(std::move(tensor_holder));
  }
  return SUCCESS;
}

class OmcWorkspaceMemBlock : public gert::GertMemBlock {
 public:
  explicit OmcWorkspaceMemBlock(void *addr) : addr_(addr) {}
  ~OmcWorkspaceMemBlock() override = default;

  void Free(int64_t stream_id) override {
    (void)stream_id;
  }

  void *GetAddr() override {
    return addr_;
  }

 private:
  void *addr_;
};

class OmcWorkspaceAllocator : public gert::GertAllocator {
 public:
  enum class Mode {
    kProbe,
    kFinal,
  };

  OmcWorkspaceAllocator(const OpDescPtr &op_desc, const RunContext &context, const Mode mode)
      : GertAllocator(static_cast<int64_t>(op_desc->GetStreamId()), gert::kOnDeviceHbm),
        op_desc_(op_desc),
        context_(context),
        mode_(mode) {}

  ~OmcWorkspaceAllocator() noexcept override {
    for (auto *block : blocks_) {
      delete block;
    }
    blocks_.clear();
  }

  gert::GertMemBlock *Malloc(size_t size) override;
  gert::GertTensorData MallocTensorData(size_t size) override;
  gert::TensorData MallocTensorDataFromL1(size_t size) override;
  void Free(gert::GertMemBlock *block) override;
  ge::graphStatus FreeAt(int64_t stream_id, gert::GertMemBlock *block) override;
  ge::graphStatus ShareFromTensorData(const gert::TensorData &td, gert::GertTensorData &gtd) override;
  int64_t GetStreamNum() override;
  ge::graphStatus SetL1Allocator(ge::Allocator *allocator) override;

  const std::vector<int64_t> &GetProbeWorkspaceSizes() const {
    return probe_workspace_sizes_;
  }

  size_t GetFinalWorkspaceCount() const {
    return final_workspace_index_;
  }

 private:
  gert::GertMemBlock *CreateBlock(void *addr);
  gert::GertMemBlock *MallocProbe(size_t size);
  gert::GertMemBlock *MallocFinal(size_t size);

  OpDescPtr op_desc_;
  const RunContext &context_;
  Mode mode_;
  int64_t probe_offset_ = 0;
  size_t final_workspace_index_ = 0U;
  std::vector<int64_t> probe_workspace_sizes_;
  std::vector<gert::GertMemBlock *> blocks_;
};

void OmcWorkspaceAllocator::Free(gert::GertMemBlock *block) {
  (void)block;
}

gert::GertTensorData OmcWorkspaceAllocator::MallocTensorData(size_t size) {
  (void)size;
  GELOGE(FAILED, "OmcWorkspaceAllocator::MallocTensorData is not supported.");
  return {};
}

gert::TensorData OmcWorkspaceAllocator::MallocTensorDataFromL1(size_t size) {
  (void)size;
  GELOGE(FAILED, "OmcWorkspaceAllocator::MallocTensorDataFromL1 is not supported.");
  return gert::TensorData();
}

ge::graphStatus OmcWorkspaceAllocator::ShareFromTensorData(const gert::TensorData &td, gert::GertTensorData &gtd) {
  (void)td;
  (void)gtd;
  GELOGE(GRAPH_FAILED, "OmcWorkspaceAllocator::ShareFromTensorData is not supported.");
  return GRAPH_FAILED;
}

ge::graphStatus OmcWorkspaceAllocator::SetL1Allocator(ge::Allocator *allocator) {
  (void)allocator;
  GELOGE(GRAPH_FAILED, "OmcWorkspaceAllocator::SetL1Allocator is not supported.");
  return GRAPH_FAILED;
}

ge::graphStatus OmcWorkspaceAllocator::FreeAt(int64_t stream_id, gert::GertMemBlock *block) {
  (void)stream_id;
  (void)block;
  return GRAPH_SUCCESS;
}

int64_t OmcWorkspaceAllocator::GetStreamNum() {
  return 1;
}

gert::GertMemBlock *OmcWorkspaceAllocator::CreateBlock(void *addr) {
  auto *block = new (std::nothrow) OmcWorkspaceMemBlock(addr);
  GE_ASSERT_NOTNULL(block, "Create OMC workspace memory block failed.");
  blocks_.push_back(block);
  return block;
}

gert::GertMemBlock *OmcWorkspaceAllocator::MallocProbe(size_t size) {
  int64_t aligned_size = 0;
  GE_ASSERT_SUCCESS(AlignWorkspaceSize(size, aligned_size));
  probe_workspace_sizes_.emplace_back(aligned_size);
  GE_ASSERT_NOTNULL(context_.dataMemBase, "Custom op %s(%s) dataMemBase is null.", op_desc_->GetNamePtr(),
                    op_desc_->GetTypePtr());
  GE_ASSERT_TRUE(context_.dataMemSize <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                 "Custom op %s(%s) dataMemSize %" PRIu64 " overflow int64.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), context_.dataMemSize);
  GE_ASSERT_TRUE(probe_offset_ <= std::numeric_limits<int64_t>::max() - static_cast<int64_t>(context_.dataMemSize),
                 "Custom op %s(%s) probe workspace logic offset overflow.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr());
  GE_ASSERT_TRUE(aligned_size <= std::numeric_limits<int64_t>::max() - probe_offset_,
                 "Custom op %s(%s) probe workspace offset overflow.", op_desc_->GetNamePtr(), op_desc_->GetTypePtr());
  void *addr = GetLogicAddr(context_.dataMemBase, static_cast<int64_t>(context_.dataMemSize) + probe_offset_);
  probe_offset_ += aligned_size;
  return CreateBlock(addr);
}

gert::GertMemBlock *OmcWorkspaceAllocator::MallocFinal(size_t size) {
  std::vector<int64_t> append_ws;
  GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc_, kAppendWs, append_ws),
                 "Custom op %s(%s) has no %s in final workspace capture.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), kAppendWs);
  GE_ASSERT_TRUE(final_workspace_index_ < append_ws.size(),
                 "Custom op %s(%s) workspace malloc count %zu exceeds recorded count %zu.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), final_workspace_index_, append_ws.size());

  int64_t aligned_size = 0;
  GE_ASSERT_SUCCESS(AlignWorkspaceSize(size, aligned_size));
  GE_ASSERT_TRUE(aligned_size == append_ws[final_workspace_index_],
                 "Custom op %s(%s) workspace[%zu] size mismatch, current %ld, recorded %ld.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), final_workspace_index_, aligned_size, append_ws[final_workspace_index_]);

  const auto workspace_offsets = op_desc_->GetWorkspace();
  const auto workspace_bytes = op_desc_->GetWorkspaceBytes();
  GE_ASSERT_TRUE(workspace_offsets.size() >= append_ws.size(),
                 "Custom op %s(%s) workspace offset size %zu is less than append workspace size %zu.",
                 op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), workspace_offsets.size(), append_ws.size());
  GE_ASSERT_TRUE(workspace_bytes.size() >= append_ws.size(),
                 "Custom op %s(%s) workspace byte size %zu is less than append workspace size %zu.",
                 op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), workspace_bytes.size(), append_ws.size());
  const size_t append_start = workspace_offsets.size() - append_ws.size();
  const size_t append_bytes_start = workspace_bytes.size() - append_ws.size();
  GE_ASSERT_TRUE(workspace_bytes[append_bytes_start + final_workspace_index_] == aligned_size,
                 "Custom op %s(%s) workspace[%zu] byte size mismatch, current %ld, recorded %ld.",
                 op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), final_workspace_index_,
                 workspace_bytes[append_bytes_start + final_workspace_index_], aligned_size);
  const int64_t offset = workspace_offsets[append_start + final_workspace_index_];
  GE_ASSERT_TRUE(offset >= 0, "Custom op %s(%s) workspace offset %ld is invalid.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), offset);
  GE_ASSERT_TRUE(static_cast<uint64_t>(offset) <= context_.dataMemSize,
                 "Custom op %s(%s) workspace offset %ld exceeds dataMemSize %" PRIu64 ".", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr(), offset, context_.dataMemSize);
  GE_ASSERT_TRUE(static_cast<uint64_t>(aligned_size) <= context_.dataMemSize - static_cast<uint64_t>(offset),
                 "Custom op %s(%s) workspace[%zu] range [%ld, %ld) exceeds dataMemSize %" PRIu64 ".",
                 op_desc_->GetNamePtr(), op_desc_->GetTypePtr(), final_workspace_index_, offset, offset + aligned_size,
                 context_.dataMemSize);

  ++final_workspace_index_;
  return CreateBlock(GetLogicAddr(context_.dataMemBase, offset));
}

gert::GertMemBlock *OmcWorkspaceAllocator::Malloc(size_t size) {
  GE_ASSERT_TRUE(size > 0U, "Custom op %s(%s) MallocWorkSpace size is zero.", op_desc_->GetNamePtr(),
                 op_desc_->GetTypePtr());
  if (mode_ == Mode::kFinal) {
    return MallocFinal(size);
  }
  return MallocProbe(size);
}

bool IsCustomOmcWorkspaceFinalMode(const OpDescPtr &op_desc) {
  bool custom_append_ws = false;
  if (!AttrUtils::GetBool(op_desc, kCustomOmcAppendWs, custom_append_ws) || !custom_append_ws) {
    return false;
  }
  std::vector<int64_t> append_ws;
  if (!AttrUtils::GetListInt(op_desc, kAppendWs, append_ws) || append_ws.empty()) {
    return false;
  }
  return (op_desc->GetWorkspace().size() >= append_ws.size()) &&
         (op_desc->GetWorkspaceBytes().size() >= append_ws.size());
}

Status CheckFinalWorkspaceCount(const OpDescPtr &op_desc, const OmcWorkspaceAllocator &workspace_allocator) {
  std::vector<int64_t> append_ws;
  GE_ASSERT_TRUE(AttrUtils::GetListInt(op_desc, kAppendWs, append_ws),
                 "Custom op %s(%s) has no %s in final workspace capture.", op_desc->GetNamePtr(), op_desc->GetTypePtr(),
                 kAppendWs);
  GE_ASSERT_TRUE(workspace_allocator.GetFinalWorkspaceCount() == append_ws.size(),
                 "Custom op %s(%s) final workspace malloc count %zu does not match recorded count %zu.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), workspace_allocator.GetFinalWorkspaceCount(),
                 append_ws.size());
  return SUCCESS;
}

enum class OfflineLaunchGenMode {
  kMobileOmcLegacySingleTask,
  kStandardOmMultiTask,
};

Status CheckOfflineLaunchTaskPlan(const OpDescPtr &op_desc, const std::vector<gert::OfflineLaunchTask> &launch_tasks,
                                  const std::vector<uint32_t> &attached_streams, const uint32_t stream_id) {
  GE_ASSERT_NOTNULL(op_desc);
  if (launch_tasks.empty()) {
    GELOGE(INTERNAL_ERROR, "Custom op did not call AddLaunch, op_name:%s, op_type:%s", op_desc->GetNamePtr(),
           op_desc->GetTypePtr());
    return INTERNAL_ERROR;
  }
  if (!attached_streams.empty()) {
    GELOGE(INTERNAL_ERROR, "Custom op attached stream count %zu is not supported, op_name:%s, op_type:%s",
           attached_streams.size(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return INTERNAL_ERROR;
  }
  for (size_t i = 0U; i < launch_tasks.size(); ++i) {
    if (launch_tasks[i].GetStreamId() != stream_id) {
      GELOGE(INTERNAL_ERROR,
             "Custom op launch[%zu] stream id %u does not match node stream id %u, op_name:%s, op_type:%s", i,
             launch_tasks[i].GetStreamId(), stream_id, op_desc->GetNamePtr(), op_desc->GetTypePtr());
      return INTERNAL_ERROR;
    }
  }
  return SUCCESS;
}

Status CheckOfflineLaunchTaskPlanForMode(const OpDescPtr &op_desc,
                                         const std::vector<gert::OfflineLaunchTask> &launch_tasks,
                                         const std::vector<uint32_t> &attached_streams, const uint32_t stream_id,
                                         const OfflineLaunchGenMode mode) {
  const auto check_ret = CheckOfflineLaunchTaskPlan(op_desc, launch_tasks, attached_streams, stream_id);
  if (check_ret != SUCCESS) {
    return check_ret;
  }
  if ((mode == OfflineLaunchGenMode::kMobileOmcLegacySingleTask) && (launch_tasks.size() != 1U)) {
    GELOGE(INTERNAL_ERROR,
           "Custom op AddLaunch count %zu is not supported in mobile OMC scenario, op_name:%s, op_type:%s",
           launch_tasks.size(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
    return INTERNAL_ERROR;
  }
  return SUCCESS;
}

struct OfflineLaunchCapture {
  std::vector<std::unique_ptr<uint8_t[]>> input_tensor_holders;
  std::vector<std::unique_ptr<uint8_t[]>> output_tensor_holders;
  std::vector<gert::OfflineLaunchTask> launch_tasks;
  std::vector<uint32_t> attached_streams;
};

Status GetOfflineLaunchOp(const OpDescPtr &op_desc, ArgUpdateableOp *&offline_launch_op) {
  auto *const base_custom_op = CustomOpFactory::CreateOrGetCustomOp(AscendString(op_desc->GetTypePtr()));
  GE_ASSERT_NOTNULL(base_custom_op, "Create custom op failed, op_name:%s, op_type:%s", op_desc->GetNamePtr(),
                    op_desc->GetTypePtr());
  offline_launch_op = dynamic_cast<ArgUpdateableOp *>(base_custom_op);
  GE_ASSERT_NOTNULL(offline_launch_op, "Custom op does not implement ArgUpdateableOp, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  return SUCCESS;
}

Status GetCustomOpStreamId(const OpDescPtr &op_desc, uint32_t &stream_id) {
  GE_ASSERT_TRUE((op_desc->GetStreamId() >= 0) &&
                     (op_desc->GetStreamId() <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())),
                 "Custom op stream id %ld is invalid, op_name:%s, op_type:%s", op_desc->GetStreamId(),
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  stream_id = static_cast<uint32_t>(op_desc->GetStreamId());
  return SUCCESS;
}

Status SetArgsOffset(const size_t slot_count, domi::KernelContext *const kernel_context) {
  GE_ASSERT_NOTNULL(kernel_context);
  GE_ASSERT_TRUE(slot_count <= ((static_cast<size_t>(std::numeric_limits<uint16_t>::max()) / kKernelArgSlotSize) + 1U),
                 "Custom kernel args count %zu exceeds max args offset.", slot_count);
  std::vector<uint16_t> args_offset;
  args_offset.reserve(slot_count);
  for (size_t i = 0U; i < slot_count; ++i) {
    const size_t offset = i * kKernelArgSlotSize;
    GE_ASSERT_TRUE(offset <= std::numeric_limits<uint16_t>::max(), "Custom kernel args offset %zu overflow.", offset);
    args_offset.emplace_back(static_cast<uint16_t>(offset));
  }
  kernel_context->set_args_offset(args_offset.data(), args_offset.size() * sizeof(uint16_t));
  return SUCCESS;
}

std::string MakeCustomLaunchPrefix(const size_t launch_index) {
  return std::string(kCustomLaunchPrefix) + std::to_string(launch_index) + "_";
}

Status SetKernelBinAttrs(const char *const kernel_name, const uint8_t *const kernel_bin_data,
                         const size_t kernel_bin_size, const OpDescPtr &op_desc, const std::string &prefix) {
  std::vector<char> kernel_bin(kernel_bin_data, kernel_bin_data + kernel_bin_size);
  auto tbe_kernel = std::make_shared<OpKernelBin>(kernel_name, std::move(kernel_bin));
  GE_ASSERT_NOTNULL(tbe_kernel, "Create OpKernelBin failed.");
  GE_ASSERT_TRUE(op_desc->SetExtAttr(prefix + OP_EXTATTR_NAME_TBE_KERNEL, tbe_kernel),
                 "Set ext attr %s failed for custom op %s(%s).", (prefix + OP_EXTATTR_NAME_TBE_KERNEL).c_str(),
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, prefix + ATTR_NAME_TBE_KERNEL_NAME, kernel_name),
                 "Set %s failed for custom op %s(%s).", (prefix + ATTR_NAME_TBE_KERNEL_NAME).c_str(),
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(AttrUtils::SetBytes(op_desc, prefix + ATTR_NAME_TBE_KERNEL_BUFFER,
                                     Buffer::CopyFrom(kernel_bin_data, kernel_bin_size)),
                 "Set %s failed for custom op %s(%s).", (prefix + ATTR_NAME_TBE_KERNEL_BUFFER).c_str(),
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  std::string binary_magic;
  if (!AttrUtils::GetStr(op_desc, TVM_ATTR_NAME_MAGIC, binary_magic) || binary_magic.empty()) {
    binary_magic = kDefaultCustomKernelMagic;
    GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, TVM_ATTR_NAME_MAGIC, binary_magic), "Set %s failed for custom op %s(%s).",
                   TVM_ATTR_NAME_MAGIC.c_str(), op_desc->GetNamePtr(), op_desc->GetTypePtr());
  }
  GE_ASSERT_TRUE(AttrUtils::SetStr(op_desc, prefix + TVM_ATTR_NAME_MAGIC, binary_magic),
                 "Set %s failed for custom op %s(%s).", (prefix + TVM_ATTR_NAME_MAGIC).c_str(), op_desc->GetNamePtr(),
                 op_desc->GetTypePtr());
  return SUCCESS;
}

Status FillKernelTask(const Node &node, const gert::OfflineLaunchTask &launch_task,
                      const std::string &kernel_attr_prefix, domi::TaskDef &task_def) {
  const auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  const auto *args_data = launch_task.GetArgsData();
  const auto args_size = launch_task.GetArgsSize();
  const auto *arg_descs = launch_task.GetArgDescs();
  const size_t slot_count = launch_task.GetArgDescCount();
  const auto *kernel_name = launch_task.GetKernelName();
  const auto *kernel_bin_data = launch_task.GetKernelBinData();
  const auto kernel_bin_size = launch_task.GetKernelBinSize();
  GE_ASSERT_TRUE(slot_count <= (std::numeric_limits<size_t>::max() / kKernelArgSlotSize),
                 "Custom op %s(%s) args count %zu overflow.", op_desc->GetNamePtr(), op_desc->GetTypePtr(), slot_count);
  GE_ASSERT_TRUE((kernel_name != nullptr) && (kernel_name[0] != '\0'), "Custom op %s(%s) kernel name is empty.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE((kernel_bin_data != nullptr) && (kernel_bin_size > 0U), "Custom op %s(%s) kernel bin is empty.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(launch_task.GetBlockDim() > 0U, "Custom op %s(%s) block dim is zero.", op_desc->GetNamePtr(),
                 op_desc->GetTypePtr());
  GE_ASSERT_TRUE((args_data != nullptr) && (arg_descs != nullptr) && (slot_count > 0U) &&
                     (args_size == (slot_count * kKernelArgSlotSize)),
                 "Custom op %s(%s) args size %zu does not match arg desc size %zu.", op_desc->GetNamePtr(),
                 op_desc->GetTypePtr(), args_size, slot_count);
  GE_ASSERT_TRUE(args_size <= std::numeric_limits<uint32_t>::max(), "Custom op %s(%s) args size %zu overflow.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), args_size);
  GE_ASSERT_TRUE(slot_count <= std::numeric_limits<uint32_t>::max(), "Custom op %s(%s) args count %zu overflow.",
                 op_desc->GetNamePtr(), op_desc->GetTypePtr(), slot_count);

  task_def.set_stream_id(launch_task.GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_sqe_num(kMaxCustomOpSqeNum);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->set_stub_func(kernel_name);
  kernel_def->set_kernel_name(kernel_name);
  kernel_def->set_block_dim(launch_task.GetBlockDim());
  kernel_def->set_args(args_data, args_size);
  kernel_def->set_args_size(static_cast<uint32_t>(args_size));

  auto *kernel_context = kernel_def->mutable_context();
  kernel_context->set_op_index(op_desc->GetId());
  const std::vector<ArgDesc> arg_desc_vec(arg_descs, arg_descs + slot_count);
  kernel_context->set_args_format(ArgsFormatDescUtils::Serialize(arg_desc_vec));
  kernel_context->set_args_count(static_cast<uint32_t>(slot_count));
  GE_ASSERT_SUCCESS(SetArgsOffset(slot_count, kernel_context));
  GE_ASSERT_SUCCESS(SetKernelBinAttrs(kernel_name, kernel_bin_data, kernel_bin_size, op_desc, kernel_attr_prefix));
  return SUCCESS;
}

Status ValidateKernelBinNames(const OpDescPtr &op_desc, const std::vector<gert::OfflineLaunchTask> &launch_tasks) {
  std::map<std::string, std::vector<uint8_t>> kernel_bins;
  for (size_t i = 0U; i < launch_tasks.size(); ++i) {
    const auto *const name = launch_tasks[i].GetKernelName();
    const auto *const data = launch_tasks[i].GetKernelBinData();
    const auto size = launch_tasks[i].GetKernelBinSize();
    GE_ASSERT_TRUE((name != nullptr) && (name[0] != '\0'),
                   "Custom op launch[%zu] kernel name is empty, op_name:%s, op_type:%s", i, op_desc->GetNamePtr(),
                   op_desc->GetTypePtr());
    GE_ASSERT_TRUE((data != nullptr) && (size > 0U),
                   "Custom op launch[%zu] kernel bin is empty, op_name:%s, op_type:%s", i, op_desc->GetNamePtr(),
                   op_desc->GetTypePtr());

    std::vector<uint8_t> current(data, data + size);
    auto iter = kernel_bins.find(name);
    if (iter == kernel_bins.end()) {
      kernel_bins.emplace(name, std::move(current));
      continue;
    }
    GE_ASSERT_TRUE(iter->second == current, "Custom op kernel name %s maps to different bins, op_name:%s, op_type:%s",
                   name, op_desc->GetNamePtr(), op_desc->GetTypePtr());
  }
  return SUCCESS;
}

Status DeclareOfflineLaunchTaskPlan(const OpDescPtr &op_desc, ArgUpdateableOp &offline_launch_op,
                                    OmcWorkspaceAllocator &workspace_allocator, const uint32_t stream_id,
                                    const OfflineLaunchGenMode mode, OfflineLaunchCapture &capture) {
  std::vector<void *> inputs = GetHoldersRawPtr(capture.input_tensor_holders);
  inputs.push_back(&workspace_allocator);
  inputs.push_back(ValueToPtr(stream_id));

  auto workspace_mems = std::make_shared<std::vector<gert::GertMemBlock *>>();
  std::vector<void *> outputs = GetHoldersRawPtr(capture.output_tensor_holders);
  outputs.push_back(workspace_mems.get());
  outputs.push_back(&capture.launch_tasks);
  outputs.push_back(&capture.attached_streams);

  auto offline_context_holder =
      gert::KernelRunContextBuilder().Inputs(std::move(inputs)).Outputs(std::move(outputs)).Build(op_desc);
  auto *const offline_context =
      reinterpret_cast<gert::OfflineLaunchContext *>(offline_context_holder.GetKernelContext());
  GE_ASSERT_NOTNULL(offline_context, "Create offline launch context failed, op_name:%s, op_type:%s",
                    op_desc->GetNamePtr(), op_desc->GetTypePtr());
  const auto declare_ret = offline_launch_op.DeclareOfflineLaunch(*offline_context);
  if (declare_ret != GRAPH_SUCCESS) {
    GELOGE(GRAPH_FAILED, "Declare offline launch failed, op_name:%s, op_type:%s", op_desc->GetNamePtr(),
           op_desc->GetTypePtr());
    return GRAPH_FAILED;
  }
  return CheckOfflineLaunchTaskPlanForMode(op_desc, capture.launch_tasks, capture.attached_streams, stream_id, mode);
}

Status UpdateOfflineLaunchWorkspaceAttrs(const OpDescPtr &op_desc, const OmcWorkspaceAllocator &workspace_allocator,
                                         const OmcWorkspaceAllocator::Mode workspace_mode) {
  if (workspace_mode == OmcWorkspaceAllocator::Mode::kFinal) {
    return CheckFinalWorkspaceCount(op_desc, workspace_allocator);
  }
  const auto &append_ws = workspace_allocator.GetProbeWorkspaceSizes();
  if (append_ws.empty()) {
    return SUCCESS;
  }
  GE_ASSERT_TRUE(AttrUtils::SetListInt(op_desc, kAppendWs, append_ws), "Set %s failed for custom op %s(%s).", kAppendWs,
                 op_desc->GetNamePtr(), op_desc->GetTypePtr());
  GE_ASSERT_TRUE(AttrUtils::SetBool(op_desc, kCustomOmcAppendWs, true), "Set %s failed for custom op %s(%s).",
                 kCustomOmcAppendWs, op_desc->GetNamePtr(), op_desc->GetTypePtr());
  return SUCCESS;
}

Status GenerateOfflineLaunchTask(const Node &node, const OpDescPtr &op_desc, RunContext &context,
                                 const OfflineLaunchGenMode mode, std::vector<domi::TaskDef> &tasks) {
  GE_ASSERT_SUCCESS(CheckStaticShape(op_desc));
  ArgUpdateableOp *offline_launch_op = nullptr;
  GE_ASSERT_SUCCESS(GetOfflineLaunchOp(op_desc, offline_launch_op));

  OfflineLaunchCapture capture;
  GE_ASSERT_SUCCESS(ConstructInputTensors(op_desc, context, capture.input_tensor_holders));
  GE_ASSERT_SUCCESS(ConstructOutputTensors(op_desc, context, capture.output_tensor_holders));
  const auto workspace_mode = IsCustomOmcWorkspaceFinalMode(op_desc) ? OmcWorkspaceAllocator::Mode::kFinal
                                                                     : OmcWorkspaceAllocator::Mode::kProbe;
  OmcWorkspaceAllocator workspace_allocator(op_desc, context, workspace_mode);
  uint32_t stream_id = 0U;
  GE_ASSERT_SUCCESS(GetCustomOpStreamId(op_desc, stream_id));
  const auto launch_task_plan_ret =
      DeclareOfflineLaunchTaskPlan(op_desc, *offline_launch_op, workspace_allocator, stream_id, mode, capture);
  if (launch_task_plan_ret != SUCCESS) {
    return launch_task_plan_ret;
  }
  GE_ASSERT_SUCCESS(UpdateOfflineLaunchWorkspaceAttrs(op_desc, workspace_allocator, workspace_mode));

  GE_ASSERT_SUCCESS(ValidateKernelBinNames(op_desc, capture.launch_tasks));
  if (mode == OfflineLaunchGenMode::kMobileOmcLegacySingleTask) {
    domi::TaskDef task_def = {};
    GE_ASSERT_SUCCESS(FillKernelTask(node, capture.launch_tasks[0], "", task_def));
    tasks.emplace_back(std::move(task_def));
    return SUCCESS;
  }

  std::vector<std::string> prefixes;
  prefixes.reserve(capture.launch_tasks.size());
  for (size_t i = 0U; i < capture.launch_tasks.size(); ++i) {
    const std::string prefix = MakeCustomLaunchPrefix(i);
    prefixes.emplace_back(prefix);
    domi::TaskDef task_def = {};
    GE_ASSERT_SUCCESS(FillKernelTask(node, capture.launch_tasks[i], prefix, task_def));
    tasks.emplace_back(std::move(task_def));
  }
  GE_ASSERT_TRUE(AttrUtils::SetListStr(op_desc, ATTR_NAME_KERNEL_NAMES_PREFIX, prefixes),
                 "Set %s failed for custom op %s(%s).", ATTR_NAME_KERNEL_NAMES_PREFIX.c_str(), op_desc->GetNamePtr(),
                 op_desc->GetTypePtr());
  return SUCCESS;
}

Status FillBasicCustomKernelTask(const Node &node, domi::TaskDef &task_def) {
  const auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  task_def.set_stream_id(op_desc->GetStreamId());
  task_def.set_type(static_cast<uint32_t>(ModelTaskType::MODEL_TASK_CUSTOM_KERNEL));
  task_def.set_sqe_num(kMaxCustomOpSqeNum);
  domi::KernelDef *kernel_def = task_def.mutable_kernel();
  kernel_def->mutable_context()->set_op_index(op_desc->GetId());
  return SUCCESS;
}

Status GenerateBasicCustomKernelTask(const Node &node, const OpDescPtr &op_desc, const std::string &soc_version,
                                     std::vector<domi::TaskDef> &tasks) {
  GELOGI("Custom op %s(%s) generate basic custom kernel task, not OMC scenario, soc_version: %s", op_desc->GetNamePtr(),
         op_desc->GetTypePtr(), soc_version.c_str());
  domi::TaskDef task_def = {};
  GE_ASSERT_SUCCESS(FillBasicCustomKernelTask(node, task_def));
  tasks.push_back(task_def);
  return SUCCESS;
}
}  // namespace
namespace custom {
REGISTER_OPS_KERNEL_BUILDER(kCustomOpKernelLibName, CustomOpsKernelBuilder);

CustomOpsKernelBuilder::~CustomOpsKernelBuilder() {
  GELOGI("CustomOpsKernelBuilder destroyed");
}

Status CustomOpsKernelBuilder::Initialize(const std::map<std::string, std::string> &options) {
  (void)options;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::Finalize() {
  return SUCCESS;
}

Status CustomOpsKernelBuilder::CalcOpRunningParam(Node &node) {
  auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);
  for (size_t i = 0; i < op_desc->GetOutputsSize(); i++) {
    if (op_desc->GetOutputDesc(i).GetShape().IsUnknownShape()) {
      GELOGI("Node[%s] output[%zu] is unknown shape.", op_desc->GetName().c_str(), i);
      continue;
    }
    int64_t tensor_size = 0;
    GE_ASSERT_SUCCESS(
        TensorUtilsEx::GetTensorMemorySizeInBytesWithAutoPadding(*op_desc->MutableOutputDesc(i), tensor_size));
    TensorUtils::SetSize(*op_desc->MutableOutputDesc(i), tensor_size);
  }
  (void)node;
  return SUCCESS;
}

Status CustomOpsKernelBuilder::GenerateTask(const Node &node, RunContext &context, std::vector<domi::TaskDef> &tasks) {
  const auto op_desc = node.GetOpDesc();
  GE_ASSERT_NOTNULL(op_desc);

  std::string soc_version;
  (void)ge::GetContext().GetOption(ge::SOC_VERSION, soc_version);

  const bool is_mobile_omc = IsMobileSocVersion(soc_version);
  const auto args_refresh_strategy = CustomOpFactory::GetArgsRefreshStrategy(AscendString(op_desc->GetTypePtr()));
  if (args_refresh_strategy == ArgsRefreshStrategy::kAnnotatedArgs) {
    const auto mode =
        is_mobile_omc ? OfflineLaunchGenMode::kMobileOmcLegacySingleTask : OfflineLaunchGenMode::kStandardOmMultiTask;
    return GenerateOfflineLaunchTask(node, op_desc, context, mode, tasks);
  }
  if (!is_mobile_omc) {
    return GenerateBasicCustomKernelTask(node, op_desc, soc_version, tasks);
  }
  // For OMC scenario, only support annotated args refresh strategy, other strategies are not supported.
  GELOGE(INTERNAL_ERROR, "Custom op %s(%s) args refresh strategy %d is not supported, soc_version: %s",
         op_desc->GetNamePtr(), op_desc->GetTypePtr(), static_cast<int>(args_refresh_strategy), soc_version.c_str());
  return INTERNAL_ERROR;
}
}  // namespace custom
}  // namespace ge
