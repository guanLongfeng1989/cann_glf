/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <string>
#include <numeric>
#include "common/checker.h"
#include "perf_param_v2.h"
#include "api_perf_register/ascendc_api_perf.h"
#include "api_perf_register/api_perf_factory.h"
#include "v35/att/api_perf_register/ascendc_api_perf_v2.h"
#include "v35/att/api_perf_register/ascendc_regbase_perf.h"
namespace att {
namespace {
// 获取 CacheLine 大小，与 TilingScheduleConfigTable 保持一致
uint32_t GetCacheLineSize() {
  return TilingScheduleConfigTableV2().GetCacheLineSize();
}

// 初始化block_len扩展所需的参数
ge::Status InitBlockLenExpandParams(const NodeDetail &node_info, const std::vector<Expr> &dims, Expr &block_len,
                                    Expr &cache_line_ele_num) {
  const size_t dim_size = dims.size();
  block_len = dims[dim_size - 1UL];
  const int32_t kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  GE_ASSERT_TRUE(data_type_size != kDataTypeSizeMap.cend(), "Check data type size failed, node[%s]",
                 node_info.ToString().c_str());
  cache_line_ele_num = CreateExpr(kCacheLineSize) / data_type_size->second;
  return ge::SUCCESS;
}

ge::Status GetBlockCount(const NodeDetail &node_info, vector<CacheLineConfig> *cache_line_config) {
  if (cache_line_config != nullptr) {
    auto dims = node_info.input_dims;
    Expr dim_product = accumulate(dims.begin(), dims.end(), CreateExpr(1), [](Expr a, Expr b) { return a * b; });
    auto iter1 = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    GE_ASSERT_TRUE(iter1 != kDataTypeSizeMap.end());
    Expr dim_product_byte = ge::sym::Mul(dim_product, iter1->second);
    if (!dim_product_byte.IsConstExpr()) {
      cache_line_config->push_back({node_info.name, dim_product_byte, GetCacheLineSize()});
    }
  }
  return ge::SUCCESS;
}

ge::Status GetLoadCase(const NodeDetail &node_info, Expr &blk, int32_t &use_case) {
  size_t dim_size = node_info.input_dims.size();
  GE_ASSERT_TRUE(!node_info.input_dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  const auto blk_len = node_info.input_dims[dim_size - 1UL];
  if (blk_len.IsConstExpr()) {
    int32_t blk_len_val;
    constexpr int32_t blk_threshold = 256U;
    blk_len.GetConstValue(blk_len_val);
    if (blk_len_val > blk_threshold) {
      use_case = kCaseOne;
    } else {
      use_case = kCaseTwo;
    }
  } else {
    const auto blk_thr = CreateExpr(256);
    blk = blk_len - blk_thr;
    use_case = kCaseDefault;
  }
  GELOGD("input dtype is %s, dim_size[%zu], block_len[%s], use_case[%d], node[%s]", node_info.input_dtype[0].c_str(),
         dim_size, blk_len.Str().get(), use_case, node_info.ToString().c_str());
  return ge::SUCCESS;
}

ge::Status InitBlockLenExpand(const NodeDetail &node_info, std::vector<Expr> &dims, Expr &block_len,
                              Expr &cache_line_ele_num, Expr &block_len_ref, int32_t &kCacheLineSize,
                              int32_t &blk_len_val, int32_t &stride_val) {
  GE_ASSERT_SUCCESS(InitBlockLenExpandParams(node_info, dims, block_len, cache_line_ele_num));
  block_len_ref = dims[dims.size() - 1UL];
  kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());
  if (block_len_ref.IsConstExpr() && node_info.gm_stride.IsConstExpr()) {
    block_len_ref.GetConstValue(blk_len_val);
    node_info.gm_stride.GetConstValue(stride_val);
    return ge::SUCCESS;
  }
  return ge::FAILED;
}

// 静态分支初始化结果
struct StaticExpandResult {
  int32_t blk_len_val{1};
  int32_t stride_val{0};
  int32_t cache_line_size{0};
  int32_t data_type_size_val{0};
  Expr cache_line_ele_num;
};

// 尝试静态初始化block_len扩展参数，成功返回ge::SUCCESS
ge::Status TryInitStaticExpand(const NodeDetail &node_info, std::vector<Expr> &dims, StaticExpandResult &result) {
  Expr block_len;
  Expr block_len_ref;
  result.cache_line_size = static_cast<int32_t>(GetCacheLineSize());
  if (InitBlockLenExpand(node_info, dims, block_len, result.cache_line_ele_num, block_len_ref, result.cache_line_size,
                         result.blk_len_val, result.stride_val) != ge::SUCCESS) {
    return ge::FAILED;
  }
  const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
  data_type_size->second.GetConstValue(result.data_type_size_val);
  return ge::SUCCESS;
}

// Load场景的block_len扩展：非连续且block_len字节<cache_line时pad到cache_line_ele_num
ge::Status ExpandLoadBlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  StaticExpandResult static_res;
  const int32_t kCacheLineSize = static_cast<int32_t>(GetCacheLineSize());

  if (TryInitStaticExpand(node_info, dims, static_res) == ge::SUCCESS) {
    int32_t block_len_bytes = static_res.blk_len_val * static_res.data_type_size_val;
    if ((block_len_bytes < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      dims[dims.size() - 1UL] = static_res.cache_line_ele_num;
    }
  } else {
    auto &block_len_ref_actual = dims[dims.size() - 1UL];
    const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    Expr cache_line_ele_num_threshold = CreateExpr(kCacheLineSize) / data_type_size->second;
    auto need_expand_checker = ge::sym::LogicalAnd({ge::sym::Gt(node_info.gm_stride, CreateExpr(0)),
                                                    ge::sym::Lt(block_len_ref_actual, cache_line_ele_num_threshold)});
    bool need_expand{false};
    if (need_expand_checker.IsConstExpr()) {
      need_expand_checker.GetConstValue(need_expand);
      block_len_ref_actual = need_expand ? std::move(static_res.cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr("load_block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto expand_case = std::make_shared<IfCase>(static_res.cache_line_ele_num);
      GE_ASSERT_NOTNULL(expand_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, need_expand_checker, CreateExpr(false), std::move(normal_case),
                                       std::move(expand_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    GELOGD("Load block len checker[%s], need_expand[%d], block_len[%s]", need_expand_checker.Serialize().get(),
           need_expand, block_len_ref_actual.Serialize().get());
  }
  return ge::SUCCESS;
}

ge::Status LoadPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_small_blk;
  Expr blk;
  Expr res_stride;
  int32_t use_case;
  GELOGD("Dma with Load: %s", node_info.ToString().c_str());
  // 非连续且block_len小于cache line时，扩展block_len到cache line大小
  std::vector<Expr> expanded_dims{node_info.input_dims};
  GE_ASSERT_SUCCESS(ExpandLoadBlockLen(node_info, perf, expanded_dims), "Expand load block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb, node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveGmToUb + "SmallBlk", node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims, CreateExpr(0)},
      res_small_blk));
  GE_ASSERT_SUCCESS(GetPerf({kMoveGmToUb + "Stride", node_info.input_dtype[0], node_info.output_dtype[0], expanded_dims,
                             node_info.gm_stride, node_info.block_count_idx},
                            res_stride));
  GE_ASSERT_SUCCESS(GetLoadCase(node_info, blk, use_case));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  if (use_case == kCaseOne) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_normal + res_stride;
  } else if (use_case == kCaseTwo) {
    perf.pipe_res[PipeType::AIV_MTE2] = res_small_blk + res_stride;
  } else {
    Expr res = CreateExpr("load_node");
    std::shared_ptr<IfCase> branch_a = std::make_shared<IfCase>(res_normal + res_stride);
    GE_ASSERT_NOTNULL(branch_a);
    std::shared_ptr<IfCase> branch_b = std::make_shared<IfCase>(res_small_blk + res_stride);
    GE_ASSERT_NOTNULL(branch_b);
    // blocklen < 512B时走branch_b；否则走branch_a
    TernaryOp ternary_op = TernaryOp(CondType::K_LT, blk, CreateExpr(0), std::move(branch_b), std::move(branch_a));
    ternary_op.SetVariable(res);
    perf.ternary_ops[res] = ternary_op;
    perf.pipe_res[PipeType::AIV_MTE2] = res;
  }
  return ge::SUCCESS;
}

ge::Status ExpandMTE3BlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims);

ge::Status StorePerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with Store: %s", node_info.ToString().c_str());
  std::vector<Expr> padded_dims{node_info.input_dims};
  // 应用MTE3场景的block_len padding（cache line大小128字节）
  GE_ASSERT_SUCCESS(ExpandMTE3BlockLen(node_info, perf, padded_dims), "Expand MTE3 block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(GetPerf(
      {kMoveUbToGm, node_info.input_dtype[0], node_info.output_dtype[0], padded_dims, CreateExpr(0)}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kMoveUbToGm + "Stride", node_info.input_dtype[0], node_info.output_dtype[0],
                             node_info.repeats, node_info.gm_stride, node_info.block_count_idx},
                            res_stride));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  perf.pipe_res[PipeType::AIV_MTE3] = res_normal + res_stride;
  return ge::SUCCESS;
}

ge::Status ExpandBlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  // 满足gm非连续且搬运小于cache line，扩展每次搬运数据量到cache line
  StaticExpandResult static_res;

  if (TryInitStaticExpand(node_info, dims, static_res) == ge::SUCCESS) {
    // 存在非连续并且block_len较小，无法并包，考虑将block_len对齐到cache line大小
    // 原有行为：block_len_ref是局部拷贝，赋值不反映到dims
    if ((static_res.blk_len_val < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      GELOGD("Nddma: block_len needs padding (static)");
    }
  } else {
    auto &block_len_ref_actual = dims[dims.size() - 1UL];
    auto &cache_line_ele_num = static_res.cache_line_ele_num;
    auto is_small_block_len_checker = ge::sym::LogicalAnd(
        {ge::sym::Gt(node_info.gm_stride, CreateExpr(0)), ge::sym::Lt(block_len_ref_actual, cache_line_ele_num)});
    bool is_small_block_len{false};
    if (is_small_block_len_checker.IsConstExpr()) {
      is_small_block_len_checker.GetConstValue(is_small_block_len);
      block_len_ref_actual = is_small_block_len ? std::move(cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr("block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto small_block_len_case = std::make_shared<IfCase>(cache_line_ele_num);
      GE_ASSERT_NOTNULL(small_block_len_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, is_small_block_len_checker, CreateExpr(false),
                                       std::move(normal_case), std::move(small_block_len_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    GELOGD("Block len checker[%s], is_small_block_len[%d], block_len[%s]", is_small_block_len_checker.Serialize().get(),
           is_small_block_len, block_len_ref_actual.Serialize().get());
  }
  return ge::SUCCESS;
}

ge::Status ExpandMTE3BlockLen(const NodeDetail &node_info, PerfOutputInfo &perf, std::vector<Expr> &dims) {
  // 满足GM非连续且搬运小于cache line，扩展每次搬运数据量到cache line大小
  StaticExpandResult static_res;

  if (TryInitStaticExpand(node_info, dims, static_res) == ge::SUCCESS) {
    // MTE3静态分支：原有行为中block_len_ref是局部拷贝，pad未反映到dims
    int32_t block_len_bytes = static_res.blk_len_val * static_res.data_type_size_val;
    if ((block_len_bytes < static_res.cache_line_size) && (static_res.stride_val > 0)) {
      GELOGD("MTE3 Store: block_len needs padding (static)");
    }
  } else {
    // 动态shape处理 - 创建三元表达式
    auto &block_len_ref_actual = dims[dims.size() - 1UL];
    auto &cache_line_ele_num = static_res.cache_line_ele_num;
    const auto &data_type_size = kDataTypeSizeMap.find(node_info.input_dtype[0]);
    Expr block_len_bytes = ge::sym::Mul(block_len_ref_actual, data_type_size->second);
    auto need_padding_checker =
        ge::sym::LogicalAnd({ge::sym::Gt(node_info.gm_stride, CreateExpr(0)),
                             ge::sym::Lt(block_len_bytes, CreateExpr(static_res.cache_line_size))});
    bool need_padding{false};
    if (need_padding_checker.IsConstExpr()) {
      need_padding_checker.GetConstValue(need_padding);
      block_len_ref_actual = need_padding ? std::move(cache_line_ele_num) : std::move(block_len_ref_actual);
    } else {
      Expr res = CreateExpr("mte3_block_len");
      auto normal_case = std::make_shared<IfCase>(block_len_ref_actual);
      GE_ASSERT_NOTNULL(normal_case);
      auto padding_case = std::make_shared<IfCase>(cache_line_ele_num);
      GE_ASSERT_NOTNULL(padding_case);
      TernaryOp ternary_op = TernaryOp(CondType::K_EQ, need_padding_checker, CreateExpr(false), std::move(normal_case),
                                       std::move(padding_case));
      ternary_op.SetVariable(res);
      perf.ternary_ops[res] = ternary_op;
      block_len_ref_actual = res;
    }
    GELOGD("MTE3 Block len padding checker[%s], need_padding[%d], block_len[%s]",
           need_padding_checker.Serialize().get(), need_padding, block_len_ref_actual.Serialize().get());
  }
  return ge::SUCCESS;
}

ge::Status NddmaPerf(const NodeDetail &node_info, PerfOutputInfo &perf) {
  Expr res_normal;
  Expr res_stride;
  GELOGD("Dma with nddma: %s", node_info.ToString().c_str());
  std::vector<Expr> dims{node_info.input_dims};
  // 将block_len先扩展到cache line再计算性能
  GE_ASSERT_TRUE(!dims.empty(), "Check node input dims failed, node[%s]", node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(ExpandBlockLen(node_info, perf, dims), "Expand block len failed, node[%s]",
                    node_info.ToString().c_str());
  GE_ASSERT_SUCCESS(
      GetPerf({kNddma, node_info.input_dtype[0], node_info.output_dtype[0], dims, node_info.gm_stride}, res_normal));
  GE_ASSERT_SUCCESS(GetPerf({kNddma + "Stride", node_info.input_dtype[0], node_info.output_dtype[0], node_info.repeats,
                             node_info.gm_stride, node_info.block_count_idx},
                            res_stride));
  GE_ASSERT_SUCCESS(GetBlockCount(node_info, perf.cache_line_config));
  perf.pipe_res[PipeType::AIV_MTE2] = res_normal + res_stride;
  return ge::SUCCESS;
}

}  // namespace

namespace ascendcapi_v2 {
namespace {
constexpr int64_t kOneStride = 32768;
constexpr int64_t kB64SymbolicTailRDivisor = 8;
constexpr int64_t kB64SymbolicFoldWidth = 8;
constexpr int64_t kB64SymbolicFoldWidth2 = 64;
constexpr int64_t kB64SymbolicFoldWidth3 = 512;
constexpr uint32_t kNormalSymbolicAvgFolds = 4U;
constexpr uint32_t kNormalSymbolicFoldRounds = 4U;
constexpr int64_t kVectorBlockBytes = 256;
constexpr int64_t kB64RegTraitNumTwoElements = 64;
constexpr double kUnalignedPenalty = 2.5;

using RegReducePerf = ge::Status (*)(const NodeDetail &, PerfOutputInfo &);
using ElementwisePerf = ge::Status (*)(const NodeDetail &, PerfOutputInfo &);

struct ReduceOpCostModel {
  RegReducePerf reduce_perf;
  ElementwisePerf elementwise_perf;
  std::string reduce_op;
  std::string binary_op;
};

ge::Status ValidateReduceContext(const ReduceApiPerfContext &context) {
  const auto &node_detail = context.node_detail;
  GE_ASSERT_TRUE(!node_detail.input_dtype.empty(), "Reduce dtype is empty.");
  GE_ASSERT_TRUE(!node_detail.output_dtype.empty(), "Reduce output dtype is empty.");
  GE_ASSERT_TRUE(node_detail.input_dims.size() == 2U, "Reduce dims must be {first,last}, node[%s].",
                 node_detail.ToString().c_str());
  GE_ASSERT_TRUE(kDataTypeSizeMap.find(node_detail.input_dtype[0]) != kDataTypeSizeMap.end(),
                 "Reduce dtype size missing, node[%s].", node_detail.ToString().c_str());
  GE_ASSERT_TRUE(kBlkEleMap.find(node_detail.input_dtype[0]) != kBlkEleMap.end(), "Reduce block map missing, node[%s].",
                 node_detail.ToString().c_str());
  GE_ASSERT_TRUE(context.merge_times.IsValid(), "Reduce merge times is invalid, node[%s].",
                 node_detail.ToString().c_str());
  return ge::SUCCESS;
}

bool IsB64Dtype(const std::string &dtype) {
  return dtype == kInt64 || dtype == kUInt64;
}

bool IsByteSupportedDtype(const std::string &dtype) {
  return dtype == kInt8 || dtype == kUInt8;
}

Expr PipeBarrierVPerf() {
  return CreateExpr(0);
}

NodeDetail MakeMicroNode(const NodeDetail &node_detail, const Expr &count) {
  NodeDetail micro = node_detail;
  micro.input_dims = {count};
  micro.output_dims = {count};
  return micro;
}

ge::Status AddPipeCost(const PerfOutputInfo &src, PipeType pipe_type, Expr &dst) {
  const auto iter = src.pipe_res.find(pipe_type);
  GE_ASSERT_TRUE(iter != src.pipe_res.end());
  dst = dst + iter->second;
  return ge::SUCCESS;
}

Expr GetRepeatEle(const std::string &dtype) {
  const auto iter = kRptEleMap.find(dtype);
  return iter == kRptEleMap.end() ? kRptSizeFloat : iter->second;
}

Expr AlignUp(const Expr &value, const Expr &alignment) {
  return ge::sym::Ceiling(value / alignment) * alignment;
}

Expr GetVectorBlockEle(const std::string &dtype) {
  return CreateExpr(kVectorBlockBytes) / kDataTypeSizeMap.at(dtype);
}

Expr MakeAlignKey(const Expr &last, const Expr &dtype_size, bool treat_one_as_aligned) {
  Expr mod_result = ge::sym::Mod(last * dtype_size, CreateExpr(32));
  return treat_one_as_aligned ? mod_result * (last - CreateExpr(1)) : mod_result;
}

ge::Status GetVectorCost(ElementwisePerf perf_func, const NodeDetail &node_detail, const Expr &count, Expr &cost) {
  PerfOutputInfo perf_out;
  GE_ASSERT_SUCCESS(perf_func(MakeMicroNode(node_detail, count), perf_out));
  cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddPipeCost(perf_out, PipeType::AIV_VEC, cost));
  return ge::SUCCESS;
}

ge::Status GetReduceCost(RegReducePerf reduce_perf, const NodeDetail &node_detail, const Expr &count, Expr &cost) {
  PerfOutputInfo perf_out;
  GE_ASSERT_SUCCESS(reduce_perf(MakeMicroNode(node_detail, count), perf_out));
  cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddPipeCost(perf_out, PipeType::AIV_VEC, cost));
  return ge::SUCCESS;
}

// 计算 repeat_time 次重复 reduce 的正确开销（单 VectorFunction 内部循环）
// = VFHead(1次) + repeat_time * (max_latency + throughput * Ceil(per_count / repeat_ele))
// 前置条件：reduce_perf 内部使用 RegVfPerf，且 VfPerfUtils::GetVFHeadCost() 与其 VFHead 常量一致
ge::Status AddNonReuseCopyCost(const ReduceApiPerfContext &context, const Expr &count, Expr &cost) {
  if (context.is_reuse_source) {
    return ge::SUCCESS;
  }
  Expr copy_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(
      GetPerf({kUb2ub, context.node_detail.input_dtype[0], context.node_detail.output_dtype[0], {count}, CreateExpr(0)},
              copy_cost));
  cost = cost + copy_cost;
  return ge::SUCCESS;
}

// 计算指定 VF 指令类型发射 instruct_count 次的开销（含 VFHead）
// 内部使用 AddVfInstructPerf 累加语义：latency 取 Max，throughput 累加
__attribute__((unused))
ge::Status VfOpCost(const std::string &vf_instruct_type, const std::string &dtype,
                    const Expr &count, const Expr &repeat_ele, uint32_t instruct_count, Expr &cost) {
  if (instruct_count == 0U) {
    cost = CreateExpr(0);
    return ge::SUCCESS;
  }
  Expr max_latency = CreateExpr(0);
  Expr throughput = CreateExpr(0);
  Expr repeat_time = ge::sym::Ceiling(count / repeat_ele);
  for (uint32_t i = 0; i < instruct_count; i++) {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(vf_instruct_type, dtype,
                                                     max_latency, throughput, repeat_time));
  }
  cost = VfPerfUtils::GetVFHeadCost() + max_latency + throughput;
  cost.Simplify();
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status VfOpCost(const std::string &vf_instruct_type, const std::string &dtype,
                    const Expr &count, uint32_t instruct_count, Expr &cost) {
  return VfOpCost(vf_instruct_type, dtype, count, GetRepeatEle(dtype), instruct_count, cost);
}

struct VfCostAccumulator {
  Expr max_latency = CreateExpr(0);
  Expr throughput = CreateExpr(0);
};

ge::Status AddVfInstructCost(const std::string &vf_instruct_type, const std::string &dtype,
                             const Expr &repeat_time, uint32_t instruct_count, VfCostAccumulator &acc) {
  for (uint32_t i = 0; i < instruct_count; ++i) {
    GE_ASSERT_SUCCESS(VfPerfUtils::AddVfInstructPerf(vf_instruct_type, dtype, acc.max_latency,
                                                     acc.throughput, repeat_time));
  }
  return ge::SUCCESS;
}

Expr GetVfGroupCost(const VfCostAccumulator &acc) {
  Expr cost = VfPerfUtils::GetVFHeadCost() + acc.max_latency + acc.throughput;
  cost.Simplify();
  return cost;
}

__attribute__((unused))
Expr GetB64RepeatEle(const std::string &dtype) {
  (void)dtype;
  return CreateExpr(kB64RegTraitNumTwoElements);
}

Expr GetRaB64VectorBlockCount(const Expr &dim_a, const std::string &dtype) {
  return AlignUp(dim_a, GetB64RepeatEle(dtype));
}

Expr GetPerInnerAxisVfCount(const Expr &outer, const Expr &inner, const Expr &repeat_ele) {
  return outer * AlignUp(inner, repeat_ele);
}

__attribute__((unused))
ge::Status BuildVfGroupCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                            const Expr &repeat_ele, uint32_t load_count, uint32_t binary_count,
                            uint32_t store_count, Expr &cost) {
  Expr load_cost = CreateExpr(0);
  Expr binary_cost = CreateExpr(0);
  Expr store_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(VfOpCost(kLoad, dtype, count, repeat_ele, load_count, load_cost));
  GE_ASSERT_SUCCESS(VfOpCost(model.binary_op, dtype, count, repeat_ele, binary_count, binary_cost));
  GE_ASSERT_SUCCESS(VfOpCost(kStore, dtype, count, repeat_ele, store_count, store_cost));
  cost = load_cost + binary_cost + store_cost;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildB64BinaryFuncCost(const ReduceOpCostModel &model, const Expr &repeat_time, Expr &cost) {
  VfCostAccumulator acc;
  const std::string compare_op = (model.binary_op == kMin) ? kLt : kGt;
  GE_ASSERT_SUCCESS(AddVfInstructCost(kEq, kUInt32, repeat_time, 1U, acc));
  GE_ASSERT_SUCCESS(AddVfInstructCost(compare_op, kUInt32, repeat_time, 2U, acc));
  GE_ASSERT_SUCCESS(AddVfInstructCost(kSelect, kUInt32, repeat_time, 5U, acc));
  GE_ASSERT_SUCCESS(AddVfInstructCost(kDuplicate, kUInt32, repeat_time, 2U, acc));
  cost = GetVfGroupCost(acc);
  return ge::SUCCESS;
}

ge::Status BuildB64BinaryCost(const ReduceOpCostModel &model, const Expr &count, const Expr &repeat_ele,
                              uint32_t binary_count, Expr &cost) {
  if (binary_count == 0U) {
    cost = CreateExpr(0);
    return ge::SUCCESS;
  }
  Expr binary_func_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildB64BinaryFuncCost(model, ge::sym::Ceiling(count / repeat_ele), binary_func_cost));
  cost = binary_func_cost * CreateExpr(static_cast<int64_t>(binary_count));
  cost.Simplify();
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status BuildB64VfGroupCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                               uint32_t load_count, uint32_t binary_count, uint32_t store_count, Expr &cost) {
  const Expr repeat_ele = GetB64RepeatEle(dtype);
  Expr load_cost = CreateExpr(0);
  Expr binary_cost = CreateExpr(0);
  Expr store_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(VfOpCost(kLoad, dtype, count, repeat_ele, load_count, load_cost));
  GE_ASSERT_SUCCESS(BuildB64BinaryCost(model, count, repeat_ele, binary_count, binary_cost));
  GE_ASSERT_SUCCESS(VfOpCost(kStore, dtype, count, repeat_ele, store_count, store_cost));
  cost = load_cost + binary_cost + store_cost;
  cost.Simplify();
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status BuildCopyOutCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                            const Expr &repeat_ele, bool b64, Expr &cost) {
  if (b64) {
    return BuildB64VfGroupCost(model, dtype, count, 1U, 0U, 1U, cost);
  }
  return BuildVfGroupCost(model, dtype, count, repeat_ele, 1U, 0U, 1U, cost);
}

__attribute__((unused))
bool IsPositiveConst(const Expr &value) {
  if (!value.IsConstExpr()) {
    return true;
  }
  int64_t const_value = 0;
  value.GetConstValue(const_value);
  return const_value > 0;
}

struct FoldFlags {
  Expr foldZero;
  Expr foldOne;
  Expr foldTwo;
  Expr foldThree;
};

struct TreeReduceParams {
  Expr mainR;       // largest power of 2 ≤ first
  Expr tailR;       // first - mainR
  Expr folds;       // log2(mainR)
  Expr mainTimes;   // folds / avgFolds
  Expr tailFolds;   // folds % avgFolds
  FoldFlags flags;
  Expr legacyFoldOne;
  Expr legacyFoldZero;
};

struct NormalSymbolicTreeSpec {
  std::string dtype;
  Expr dim_r;
  Expr count;
  Expr repeat_ele;
  uint32_t inplace_load_count;
  uint32_t main_load_count;
  uint32_t tail_load_count;
  uint32_t store_count;
};

Expr MakeBoolExpr(bool value) {
  return CreateExpr(value ? 1 : 0);
}

uint32_t CalculateMainRConst(uint32_t dim_r) {
  uint32_t main_r = 1U;
  while (main_r <= (dim_r / 2U)) {
    main_r <<= 1U;
  }
  return main_r;
}

uint32_t CalculateFoldsConst(uint32_t main_r) {
  uint32_t folds = 0U;
  while (main_r > 1U) {
    main_r >>= 1U;
    folds++;
  }
  return folds;
}

FoldFlags CalculateFoldFlagsConst(uint16_t tail_folds, bool supports_fold_three) {
  FoldFlags flags;
  flags.foldZero = MakeBoolExpr(tail_folds == 0U);
  flags.foldOne = MakeBoolExpr(tail_folds == 1U);
  flags.foldTwo = MakeBoolExpr(tail_folds == 2U);
  flags.foldThree = MakeBoolExpr(supports_fold_three && tail_folds == 3U);
  return flags;
}

void SetLegacyFoldFlags(uint32_t tail_folds, TreeReduceParams &params) {
  params.legacyFoldOne = MakeBoolExpr(tail_folds >= 1U);
  params.legacyFoldZero = MakeBoolExpr(tail_folds >= 2U);
}

ge::Status CalculateTreeReduceParams(const Expr &dim_r, uint32_t avg_folds, bool supports_fold_three,
                                     TreeReduceParams &params) {
  if (dim_r.IsConstExpr()) {
    int64_t dim_r_val = 0;
    dim_r.GetConstValue(dim_r_val);
    GE_ASSERT_TRUE(dim_r_val > 0, "Reduce RA dimR must be positive.");
    const uint32_t main_r = CalculateMainRConst(static_cast<uint32_t>(dim_r_val));
    const uint32_t folds = CalculateFoldsConst(main_r);
    const uint32_t main_times = folds / avg_folds;
    const uint32_t tail_folds = folds % avg_folds;
    params.mainR = CreateExpr(static_cast<int64_t>(main_r));
    params.tailR = CreateExpr(dim_r_val - static_cast<int64_t>(main_r));
    params.folds = CreateExpr(static_cast<int64_t>(folds));
    params.mainTimes = CreateExpr(static_cast<int64_t>(main_times));
    params.tailFolds = CreateExpr(static_cast<int64_t>(tail_folds));
    params.flags = CalculateFoldFlagsConst(static_cast<uint16_t>(tail_folds), supports_fold_three);
    SetLegacyFoldFlags(tail_folds, params);
    return ge::SUCCESS;
  }

  GELOGW("[ATT Reduce] dim_r is symbolic, using conservative tree reduce params.");
  params.mainR = dim_r;
  params.tailR = CreateExpr(0);
  params.folds = CreateExpr(0);
  params.mainTimes = CreateExpr(0);
  params.tailFolds = CreateExpr(0);
  params.flags = CalculateFoldFlagsConst(0U, supports_fold_three);
  SetLegacyFoldFlags(0U, params);
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status ApplyAlignedNonReuseAdjustment(bool is_reuse_source, uint32_t avg_folds, bool supports_fold_three,
                                          TreeReduceParams &params) {
  if (is_reuse_source || !params.tailR.IsConstExpr() || !params.mainR.IsConstExpr()) {
    return ge::SUCCESS;
  }

  int64_t tail_r = 0;
  int64_t main_r = 0;
  params.tailR.GetConstValue(tail_r);
  params.mainR.GetConstValue(main_r);
  if (tail_r != 0 || main_r <= 1) {
    return ge::SUCCESS;
  }

  const uint32_t adjusted_main_r = static_cast<uint32_t>(main_r / 2);
  const uint32_t folds = CalculateFoldsConst(adjusted_main_r);
  const uint32_t main_times = folds / avg_folds;
  const uint32_t tail_folds = folds % avg_folds;
  params.mainR = CreateExpr(static_cast<int64_t>(adjusted_main_r));
  params.tailR = CreateExpr(static_cast<int64_t>(adjusted_main_r));
  params.folds = CreateExpr(static_cast<int64_t>(folds));
  params.mainTimes = CreateExpr(static_cast<int64_t>(main_times));
  params.tailFolds = CreateExpr(static_cast<int64_t>(tail_folds));
  params.flags = CalculateFoldFlagsConst(static_cast<uint16_t>(tail_folds), supports_fold_three);
  SetLegacyFoldFlags(tail_folds, params);
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status AddMainFoldCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                           const Expr &repeat_ele, const TreeReduceParams &params, uint32_t avg_folds, bool b64,
                           Expr &cost) {
  const uint32_t load_count = 1U << avg_folds;
  const uint32_t binary_count = load_count - 1U;
  Expr per_group = CreateExpr(0);
  if (b64) {
    GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, load_count, binary_count, 1U, per_group));
  } else {
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, count, repeat_ele, load_count, binary_count, 1U, per_group));
  }

  if (!params.mainTimes.IsConstExpr()) {
    cost = cost + params.mainR * per_group;
    return ge::SUCCESS;
  }

  int64_t main_times_val = 0;
  params.mainTimes.GetConstValue(main_times_val);
  Expr current_r = params.mainR;
  const Expr group_width = CreateExpr(static_cast<int64_t>(1ULL << avg_folds));
  for (int64_t i = 0; i < main_times_val; i++) {
    current_r = current_r / group_width;
    cost = cost + current_r * per_group;
  }
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status AddTailFoldCaseCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                               const Expr &repeat_ele, bool b64, uint32_t load_count, uint32_t binary_count,
                               uint32_t store_count, Expr &cost) {
  Expr case_cost = CreateExpr(0);
  if (b64) {
    GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, load_count, binary_count, store_count, case_cost));
  } else {
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, count, repeat_ele, load_count, binary_count, store_count,
                                       case_cost));
  }
  cost = cost + case_cost;
  return ge::SUCCESS;
}

__attribute__((unused))
ge::Status AddTailFoldCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &count,
                           const Expr &repeat_ele, const FoldFlags &flags, bool b64, Expr &cost) {
  if (IsPositiveConst(flags.foldOne)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, count, repeat_ele, b64, 2U, 1U, 1U, cost));
  }
  if (IsPositiveConst(flags.foldTwo)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, count, repeat_ele, b64, 4U, 3U, 1U, cost));
  }
  if (!b64 && IsPositiveConst(flags.foldThree)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, count, repeat_ele, b64, 8U, 7U, 1U, cost));
  }
  if (IsPositiveConst(flags.foldZero)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, count, repeat_ele, b64, 1U, 0U, 1U, cost));
  }
  return ge::SUCCESS;
}

ge::Status SelectByAlignment(const std::string &var_name, const Expr &align_key, const Expr &aligned_cost,
                             const Expr &unaligned_cost, PerfOutputInfo &perf, Expr &cost) {
  auto aligned_case = std::make_shared<IfCase>(aligned_cost);
  GE_ASSERT_NOTNULL(aligned_case);
  auto unaligned_case = std::make_shared<IfCase>(unaligned_cost);
  GE_ASSERT_NOTNULL(unaligned_case);
  TernaryOp ternary_op =
      TernaryOp(CondType::K_EQ, align_key, CreateExpr(0), std::move(aligned_case), std::move(unaligned_case));
  cost = CreateExpr(var_name.c_str());
  ternary_op.SetVariable(cost);
  perf.ternary_ops[cost] = ternary_op;
  return ge::SUCCESS;
}

ge::Status BuildArB64AlignedCost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                                 ElementwisePerf elementwise_perf, Expr &cost) {
  (void)elementwise_perf;
  const auto &nd = context.node_detail;
  const Expr first = nd.input_dims[0];
  const Expr last = nd.input_dims[1];
  const Expr count = GetPerInnerAxisVfCount(first, last, GetB64RepeatEle(nd.input_dtype[0]));
  Expr reduce_cost = CreateExpr(0);
  Expr fold_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, count, reduce_cost));
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, count, fold_cost));
  cost = reduce_cost + fold_cost;
  GE_ASSERT_SUCCESS(AddNonReuseCopyCost(context, count, cost));
  return ge::SUCCESS;
}

ge::Status BuildArB64UnalignedCost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                                   ElementwisePerf elementwise_perf, Expr &cost) {
  (void)elementwise_perf;
  const auto &nd = context.node_detail;
  const Expr first = nd.input_dims[0];
  const Expr last = nd.input_dims[1];
  const Expr count = GetPerInnerAxisVfCount(first, last, GetB64RepeatEle(nd.input_dtype[0]));
  Expr reduce_cost = CreateExpr(0);
  Expr fold_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, count, reduce_cost));
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, count, fold_cost));
  cost = (reduce_cost + fold_cost) * CreateExpr(kUnalignedPenalty);
  GE_ASSERT_SUCCESS(AddNonReuseCopyCost(context, count, cost));
  return ge::SUCCESS;
}

ge::Status BuildArB64Cost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                          ElementwisePerf elementwise_perf, PerfOutputInfo &perf, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr last = nd.input_dims[1];
  const Expr dtype_size = kDataTypeSizeMap.at(nd.input_dtype[0]);
  Expr aligned_cost = CreateExpr(0);
  Expr unaligned_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildArB64AlignedCost(context, reduce_perf, elementwise_perf, aligned_cost));
  GE_ASSERT_SUCCESS(BuildArB64UnalignedCost(context, reduce_perf, elementwise_perf, unaligned_cost));
  return SelectByAlignment("reduce_ar_b64_align_case", MakeAlignKey(last, dtype_size, false), aligned_cost,
                           unaligned_cost, perf, cost);
}

ge::Status BuildArNormalAlignedCost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                                    ElementwisePerf elementwise_perf, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr first = nd.input_dims[0];
  const Expr last = nd.input_dims[1];
  const Expr ele_per_blk = kBlkEleMap.at(nd.input_dtype[0]);
  Expr blk_count = last / ele_per_blk;
  Expr blk_tail = last - blk_count * ele_per_blk;
  Expr blk_pad = ge::sym::Ceiling(blk_tail / (blk_tail + CreateExpr(1)));
  Expr first_repeat = first / kMaxRepeatTime;
  Expr repeat_tail = first - first_repeat * kMaxRepeatTime;
  Expr block_reduce_cost = CreateExpr(0);
  Expr block_fold_cost = CreateExpr(0);
  Expr repeat_fold_cost = CreateExpr(0);
  Expr tail_fold_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, first * ele_per_blk, block_reduce_cost));
  GE_ASSERT_SUCCESS(GetVectorCost(elementwise_perf, nd, first * ele_per_blk, block_fold_cost));
  GE_ASSERT_SUCCESS(GetVectorCost(elementwise_perf, nd, kMaxRepeatTime, repeat_fold_cost));
  GE_ASSERT_SUCCESS(GetVectorCost(elementwise_perf, nd, repeat_tail, tail_fold_cost));
  cost = blk_count * block_fold_cost + blk_pad * first_repeat * repeat_fold_cost + blk_pad * tail_fold_cost +
         block_reduce_cost;
  GE_ASSERT_SUCCESS(AddNonReuseCopyCost(context, first * last, cost));
  return ge::SUCCESS;
}

ge::Status BuildArNormalUnalignedCost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                                      ElementwisePerf elementwise_perf, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr first = nd.input_dims[0];
  const Expr last = nd.input_dims[1];
  const Expr segment_first =
      IsByteSupportedDtype(nd.input_dtype[0]) ? ge::sym::Min(first, CreateExpr(kOneStride)) : first;
  const Expr segments =
      IsByteSupportedDtype(nd.input_dtype[0]) ? ge::sym::Ceiling(first / CreateExpr(kOneStride)) : CreateExpr(1);
  const Expr count = GetPerInnerAxisVfCount(segment_first, last, GetRepeatEle(nd.input_dtype[0]));
  Expr reduce_cost = CreateExpr(0);
  Expr fold_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(GetReduceCost(reduce_perf, nd, count, reduce_cost));
  GE_ASSERT_SUCCESS(GetVectorCost(elementwise_perf, nd, count, fold_cost));
  cost = segments * (reduce_cost + fold_cost) * CreateExpr(kUnalignedPenalty);
  GE_ASSERT_SUCCESS(AddNonReuseCopyCost(context, count, cost));
  return ge::SUCCESS;
}

ge::Status BuildArNormalCost(const ReduceApiPerfContext &context, RegReducePerf reduce_perf,
                             ElementwisePerf elementwise_perf, PerfOutputInfo &perf, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr last = nd.input_dims[1];
  const Expr dtype_size = kDataTypeSizeMap.at(nd.input_dtype[0]);
  Expr aligned_cost = CreateExpr(0);
  Expr unaligned_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildArNormalAlignedCost(context, reduce_perf, elementwise_perf, aligned_cost));
  GE_ASSERT_SUCCESS(BuildArNormalUnalignedCost(context, reduce_perf, elementwise_perf, unaligned_cost));
  return SelectByAlignment("reduce_ar_normal_align_case", MakeAlignKey(last, dtype_size, true), aligned_cost,
                           unaligned_cost, perf, cost);
}

Expr BuildSymbolicB64MainFoldTimes(const Expr &dim_r) {
  return ge::sym::Ceiling(dim_r / CreateExpr(kB64SymbolicFoldWidth)) +
         ge::sym::Ceiling(dim_r / CreateExpr(kB64SymbolicFoldWidth2)) +
         ge::sym::Ceiling(dim_r / CreateExpr(kB64SymbolicFoldWidth3));
}

Expr BuildSymbolicMainFoldTimes(const Expr &dim_r, uint32_t avg_folds, uint32_t rounds) {
  Expr fold_width = CreateExpr(static_cast<int64_t>(1ULL << avg_folds));
  Expr divisor = fold_width;
  Expr times = CreateExpr(0);
  for (uint32_t i = 0U; i < rounds; ++i) {
    times = times + ge::sym::Ceiling(dim_r / divisor);
    divisor = divisor * fold_width;
  }
  return times;
}

Expr BuildSymbolicTailTimes(const Expr &dim_r, uint32_t avg_folds) {
  return ge::sym::Ceiling(dim_r / CreateExpr(static_cast<int64_t>(1ULL << avg_folds)));
}

ge::Status BuildRaB64AlignedSymbolicCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &dim_r,
                                         const Expr &count, Expr &cost) {
  Expr inplace_one = CreateExpr(0);
  Expr main_fold_one = CreateExpr(0);
  Expr tail_fold_one = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 2U, 1U, 1U, inplace_one));
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 8U, 7U, 1U, main_fold_one));
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 2U, 1U, 1U, tail_fold_one));

  cost = ge::sym::Ceiling(dim_r / CreateExpr(kB64SymbolicTailRDivisor)) * inplace_one +
         BuildSymbolicB64MainFoldTimes(dim_r) * main_fold_one + tail_fold_one;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaB64UnalignedSymbolicCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &dim_r,
                                           const Expr &count, Expr &cost) {
  Expr inplace_one = CreateExpr(0);
  Expr main_fold_one = CreateExpr(0);
  Expr tail_fold_one = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 4U, 1U, 2U, inplace_one));
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 8U, 7U, 1U, main_fold_one));
  GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 2U, 1U, 1U, tail_fold_one));

  cost = ge::sym::Ceiling(dim_r / CreateExpr(kB64SymbolicTailRDivisor)) * inplace_one +
         BuildSymbolicB64MainFoldTimes(dim_r) * main_fold_one + tail_fold_one;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalSymbolicTreeCost(const ReduceOpCostModel &model, const NormalSymbolicTreeSpec &spec,
                                         Expr &cost) {
  Expr inplace_one = CreateExpr(0);
  Expr main_fold_one = CreateExpr(0);
  Expr tail_fold_one = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, spec.dtype, spec.count, spec.repeat_ele, spec.inplace_load_count, 1U,
                                     spec.store_count, inplace_one));
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, spec.dtype, spec.count, spec.repeat_ele, spec.main_load_count,
                                     spec.main_load_count - 1U, spec.store_count, main_fold_one));
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, spec.dtype, spec.count, spec.repeat_ele, spec.tail_load_count,
                                     spec.tail_load_count - 1U, spec.store_count, tail_fold_one));

  cost = BuildSymbolicTailTimes(spec.dim_r, kNormalSymbolicAvgFolds) * inplace_one +
         BuildSymbolicMainFoldTimes(spec.dim_r, kNormalSymbolicAvgFolds, kNormalSymbolicFoldRounds) * main_fold_one +
         tail_fold_one;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaB64AlignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetB64RepeatEle(dtype);
  const Expr count = GetRaB64VectorBlockCount(dim_a, dtype);
  if (!dim_r.IsConstExpr()) {
    return BuildRaB64AlignedSymbolicCost(model, dtype, dim_r, count, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 3U, false, params));
  if (params.mainR.IsConstExpr()) {
    int64_t main_r = 0;
    params.mainR.GetConstValue(main_r);
    if (main_r == 1) {
      GE_ASSERT_SUCCESS(BuildCopyOutCost(model, dtype, dim_a, repeat_ele, true, cost));
      return ge::SUCCESS;
    }
  }
  GE_ASSERT_SUCCESS(ApplyAlignedNonReuseAdjustment(context.is_reuse_source, 3U, false, params));

  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 2U, 1U, 1U, inplace_one));
    inplace_add = params.tailR * inplace_one;
  }

  Expr main_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddMainFoldCost(model, dtype, count, repeat_ele, params, 3U, true, main_fold));
  Expr tail_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddTailFoldCost(model, dtype, count, repeat_ele, params.flags, true, tail_fold));

  cost = inplace_add + main_fold + tail_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaB64UnalignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetB64RepeatEle(dtype);
  const Expr count = GetRaB64VectorBlockCount(dim_a, dtype);
  if (!dim_r.IsConstExpr()) {
    return BuildRaB64UnalignedSymbolicCost(model, dtype, dim_r, count, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 3U, false, params));

  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildB64VfGroupCost(model, dtype, count, 4U, 1U, 2U, inplace_one));
    inplace_add = params.tailR * inplace_one;
  }

  Expr main_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddMainFoldCost(model, dtype, count, repeat_ele, params, 3U, true, main_fold));
  Expr tail_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddTailFoldCost(model, dtype, count, repeat_ele, params.flags, true, tail_fold));

  cost = inplace_add + main_fold + tail_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaB64Cost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, PerfOutputInfo &perf,
                          Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr last = nd.input_dims[1];
  const Expr dtype_size = kDataTypeSizeMap.at(nd.input_dtype[0]);
  GELOGD("[ATT Reduce] RA-B64 vector block: last[%s], vector_block_ele[%s], perf_count[%s], node[%s].",
         last.Str().get(), GetB64RepeatEle(nd.input_dtype[0]).Str().get(),
         GetRaB64VectorBlockCount(last, nd.input_dtype[0]).Str().get(), nd.name.c_str());
  Expr aligned_cost = CreateExpr(0);
  Expr unaligned_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildRaB64AlignedCost(context, model, aligned_cost));
  GE_ASSERT_SUCCESS(BuildRaB64UnalignedCost(context, model, unaligned_cost));
  return SelectByAlignment("reduce_ra_b64_align_case", MakeAlignKey(last, dtype_size, false), aligned_cost,
                           unaligned_cost, perf, cost);
}

Expr GetNormalVlSize(const std::string &dtype) {
  return GetRepeatEle(dtype);
}

ge::Status BuildRaNormalConcatAlignedSymbolicCost(const ReduceOpCostModel &model,
                                                  const NormalSymbolicTreeSpec &spec, Expr &cost) {
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, spec.dtype, spec.count, spec.repeat_ele, 2U, 1U, 1U, cost));
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalConcatAlignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model,
                                          Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetNormalVlSize(dtype);
  if (dim_r.IsConstExpr()) {
    int64_t dim_r_val = 0;
    dim_r.GetConstValue(dim_r_val);
    if (dim_r_val == 1) {
      return BuildCopyOutCost(model, dtype, dim_a, repeat_ele, false, cost);
    }
    if (dim_r_val == 2) {
      return BuildVfGroupCost(model, dtype, dim_a, repeat_ele, 2U, 1U, 1U, cost);
    }
  } else {
    NormalSymbolicTreeSpec spec{dtype, dim_r, dim_r * dim_a, repeat_ele, 2U, 2U, 2U, 1U};
    return BuildRaNormalConcatAlignedSymbolicCost(model, spec, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 1U, false, params));
  GE_ASSERT_SUCCESS(ApplyAlignedNonReuseAdjustment(context.is_reuse_source, 1U, false, params));
  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, params.tailR * dim_a, repeat_ele, 2U, 1U, 1U, inplace_one));
    inplace_add = inplace_one;
  }

  Expr fold_cost = CreateExpr(0);
  if (params.folds.IsConstExpr()) {
    int64_t fold_time = 0;
    params.folds.GetConstValue(fold_time);
    Expr current_r = params.mainR;
    for (int64_t idx = 1; idx < fold_time; idx++) {
      current_r = current_r / kSymTwo;
      Expr fold_one = CreateExpr(0);
      GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, current_r * dim_a, repeat_ele, 2U, 1U, 1U, fold_one));
      fold_cost = fold_cost + fold_one;
    }
  }

  Expr final_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, dim_a, repeat_ele, 2U, 1U, 1U, final_fold));
  cost = inplace_add + fold_cost + final_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalLessThanVlAlignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model,
                                              Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetNormalVlSize(dtype);
  if (dim_r.IsConstExpr()) {
    int64_t dim_r_val = 0;
    dim_r.GetConstValue(dim_r_val);
    if (dim_r_val == 1) {
      return BuildCopyOutCost(model, dtype, dim_a, repeat_ele, false, cost);
    }
  } else {
    NormalSymbolicTreeSpec spec{dtype, dim_r, dim_a, repeat_ele, 2U, 16U, 2U, 1U};
    return BuildRaNormalSymbolicTreeCost(model, spec, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 4U, true, params));
  GE_ASSERT_SUCCESS(ApplyAlignedNonReuseAdjustment(context.is_reuse_source, 4U, true, params));
  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, params.tailR * dim_a, repeat_ele, 2U, 1U, 1U, inplace_one));
    inplace_add = inplace_one;
  }

  Expr main_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddMainFoldCost(model, dtype, dim_a, repeat_ele, params, 4U, false, main_fold));
  Expr tail_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddTailFoldCost(model, dtype, dim_a, repeat_ele, params.flags, false, tail_fold));
  cost = inplace_add + main_fold + tail_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalOverVlAlignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model,
                                          Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetNormalVlSize(dtype);
  const Expr count = AlignUp(dim_a, repeat_ele);
  if (!dim_r.IsConstExpr()) {
    NormalSymbolicTreeSpec spec{dtype, dim_r, count, repeat_ele, 2U, 16U, 2U, 1U};
    return BuildRaNormalSymbolicTreeCost(model, spec, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 4U, true, params));
  if (params.mainR.IsConstExpr()) {
    int64_t main_r = 0;
    params.mainR.GetConstValue(main_r);
    if (main_r == 1) {
      return BuildCopyOutCost(model, dtype, dim_a, repeat_ele, false, cost);
    }
  }
  GE_ASSERT_SUCCESS(ApplyAlignedNonReuseAdjustment(context.is_reuse_source, 4U, true, params));

  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, count, repeat_ele, 2U, 1U, 1U, inplace_one));
    inplace_add = params.tailR * inplace_one;
  }

  Expr main_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddMainFoldCost(model, dtype, count, repeat_ele, params, 4U, false, main_fold));
  Expr tail_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddTailFoldCost(model, dtype, count, repeat_ele, params.flags, false, tail_fold));
  cost = inplace_add + main_fold + tail_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalAlignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_a = nd.input_dims[1];
  const Expr vl_size = GetNormalVlSize(nd.input_dtype[0]);
  if (!dim_a.IsConstExpr()) {
    return BuildRaNormalOverVlAlignedCost(context, model, cost);
  }

  int64_t dim_a_val = 0;
  int64_t vl_size_val = 0;
  dim_a.GetConstValue(dim_a_val);
  vl_size.GetConstValue(vl_size_val);
  if (dim_a_val <= vl_size_val / 2 || dim_a_val > 65535) {
    return BuildRaNormalConcatAlignedCost(context, model, cost);
  }
  if (dim_a_val <= vl_size_val) {
    return BuildRaNormalLessThanVlAlignedCost(context, model, cost);
  }
  return BuildRaNormalOverVlAlignedCost(context, model, cost);
}

ge::Status AddNormalUnalignedMainFoldCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &dim_a,
                                          const Expr &repeat_ele, const TreeReduceParams &params, Expr &cost) {
  Expr per_group = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, dim_a, repeat_ele, 32U, 15U, 2U, per_group));
  if (!params.mainTimes.IsConstExpr()) {
    cost = params.mainR * per_group;
    return ge::SUCCESS;
  }

  cost = CreateExpr(0);
  int64_t main_times = 0;
  params.mainTimes.GetConstValue(main_times);
  Expr current_r = params.mainR;
  for (int64_t idx = 0; idx < main_times; idx++) {
    current_r = current_r / CreateExpr(16);
    cost = cost + current_r * per_group;
  }
  return ge::SUCCESS;
}

ge::Status AddNormalUnalignedTailFoldCost(const ReduceOpCostModel &model, const std::string &dtype, const Expr &dim_a,
                                          const Expr &repeat_ele, const FoldFlags &flags, Expr &cost) {
  cost = CreateExpr(0);
  if (IsPositiveConst(flags.foldOne)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, dim_a, repeat_ele, false, 4U, 1U, 2U, cost));
  }
  if (IsPositiveConst(flags.foldTwo)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, dim_a, repeat_ele, false, 8U, 3U, 2U, cost));
  }
  if (IsPositiveConst(flags.foldThree)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, dim_a, repeat_ele, false, 16U, 7U, 2U, cost));
  }
  if (IsPositiveConst(flags.foldZero)) {
    GE_ASSERT_SUCCESS(AddTailFoldCaseCost(model, dtype, dim_a, repeat_ele, false, 2U, 0U, 2U, cost));
  }
  return ge::SUCCESS;
}

ge::Status BuildRaNormalUnalignedCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model,
                                      Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr dim_r = nd.input_dims[0];
  const Expr dim_a = nd.input_dims[1];
  const std::string &dtype = nd.input_dtype[0];
  const Expr repeat_ele = GetNormalVlSize(dtype);
  if (!dim_r.IsConstExpr()) {
    NormalSymbolicTreeSpec spec{dtype, dim_r, dim_a, repeat_ele, 4U, 32U, 4U, 2U};
    return BuildRaNormalSymbolicTreeCost(model, spec, cost);
  }

  TreeReduceParams params;
  GE_ASSERT_SUCCESS(CalculateTreeReduceParams(dim_r, 4U, true, params));
  Expr inplace_add = CreateExpr(0);
  if (IsPositiveConst(params.tailR)) {
    Expr inplace_one = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildVfGroupCost(model, dtype, dim_a, repeat_ele, 4U, 1U, 2U, inplace_one));
    inplace_add = params.tailR * inplace_one;
  }

  Expr main_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddNormalUnalignedMainFoldCost(model, dtype, dim_a, repeat_ele, params, main_fold));
  Expr tail_fold = CreateExpr(0);
  GE_ASSERT_SUCCESS(AddNormalUnalignedTailFoldCost(model, dtype, dim_a, repeat_ele, params.flags, tail_fold));
  cost = inplace_add + main_fold + tail_fold;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildRaNormalCost(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, PerfOutputInfo &perf,
                             Expr &cost) {
  const auto &nd = context.node_detail;
  const Expr last = nd.input_dims[1];
  const Expr dtype_size = kDataTypeSizeMap.at(nd.input_dtype[0]);
  Expr aligned_cost = CreateExpr(0);
  Expr unaligned_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildRaNormalAlignedCost(context, model, aligned_cost));
  GE_ASSERT_SUCCESS(BuildRaNormalUnalignedCost(context, model, unaligned_cost));
  return SelectByAlignment("reduce_ra_normal_align_case", MakeAlignKey(last, dtype_size, false), aligned_cost,
                           unaligned_cost, perf, cost);
}

Expr GetMergeTempSize(const ReduceApiPerfContext &context) {
  return AlignUp(context.merge_size, GetVectorBlockEle(context.node_detail.input_dtype[0]));
}

ge::Status BuildMergeCopyCost(const ReduceApiPerfContext &context, const Expr &temp_size, Expr &cost) {
  GE_ASSERT_SUCCESS(GetPerf({kUb2ub,
                             context.node_detail.input_dtype[0],
                             context.node_detail.output_dtype[0],
                             {temp_size},
                             CreateExpr(0)},
                            cost));
  return ge::SUCCESS;
}

ge::Status BuildMergeElementwiseCost(const ReduceApiPerfContext &context, ElementwisePerf elementwise_perf,
                                     const Expr &temp_size, Expr &cost) {
  PerfOutputInfo elem_perf;
  NodeDetail elem_nd = context.node_detail;
  elem_nd.input_dims = {temp_size};
  elem_nd.output_dims = {temp_size};
  GE_ASSERT_SUCCESS(elementwise_perf(elem_nd, elem_perf));
  GE_ASSERT_SUCCESS(AddPipeCost(elem_perf, PipeType::AIV_VEC, cost));
  return ge::SUCCESS;
}

ge::Status BuildMultiReduceCopyMergeCost(const ReduceApiPerfContext &context, ElementwisePerf elementwise_perf,
                                         const Expr &temp_size, Expr &cost) {
  Expr copy_cost = CreateExpr(0);
  Expr elementwise_cost = CreateExpr(0);
  GE_ASSERT_SUCCESS(BuildMergeCopyCost(context, temp_size, copy_cost));
  GE_ASSERT_SUCCESS(BuildMergeElementwiseCost(context, elementwise_perf, temp_size, elementwise_cost));
  cost = (copy_cost + (context.merge_times - CreateExpr(1)) * elementwise_cost) / context.merge_times;
  cost.Simplify();
  return ge::SUCCESS;
}

ge::Status BuildMergeCost(const ReduceApiPerfContext &context, ElementwisePerf elementwise_perf, Expr &cost) {
  cost = PipeBarrierVPerf();
  const Expr temp_size = GetMergeTempSize(context);
  GELOGD("[ATT Reduce] merge perf size: merge_size[%s], vector_block_ele[%s], temp_size[%s], node[%s].",
         context.merge_size.Str().get(), GetVectorBlockEle(context.node_detail.input_dtype[0]).Str().get(),
         temp_size.Str().get(), context.node_detail.name.c_str());
  if (context.merge_mode == ReduceMergeMode::kCopy) {
    Expr merge_cost = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildMultiReduceCopyMergeCost(context, elementwise_perf, temp_size, merge_cost));
    cost = cost + merge_cost;
  } else if (context.merge_mode == ReduceMergeMode::kMergeByElementwise) {
    GE_ASSERT_SUCCESS(BuildMergeElementwiseCost(context, elementwise_perf, temp_size, cost));
  }
  return ge::SUCCESS;
}
}  // namespace

ge::Status ReduceApiPerf(const ReduceApiPerfContext &context, const ReduceOpCostModel &model, PerfOutputInfo &perf) {
  GE_ASSERT_SUCCESS(ValidateReduceContext(context));
  const auto &nd = context.node_detail;
  const bool is_b64 = IsB64Dtype(nd.input_dtype[0]);
  GELOGD("[ATT Reduce] ReduceApiPerf: dtype[%s], dims[%s], pattern[%s], b64[%d], reuse[%d], merge[%d], "
         "merge_times[%s], node[%s].",
         nd.input_dtype[0].c_str(), nd.ToString().c_str(), context.pattern == ReducePattern::kAR ? "AR" : "RA",
         static_cast<int32_t>(is_b64), static_cast<int32_t>(context.is_reuse_source),
         static_cast<int32_t>(context.merge_mode), context.merge_times.Str().get(), nd.name.c_str());
  Expr total = CreateExpr(0);
  if (context.pattern == ReducePattern::kAR && is_b64) {
    GELOGD("[ATT Reduce] ReduceApiPerf: branch AR-B64, node[%s].", nd.name.c_str());
    GE_ASSERT_SUCCESS(BuildArB64Cost(context, model.reduce_perf, model.elementwise_perf, perf, total));
  } else if (context.pattern == ReducePattern::kAR) {
    GELOGD("[ATT Reduce] ReduceApiPerf: branch AR-normal, node[%s].", nd.name.c_str());
    GE_ASSERT_SUCCESS(BuildArNormalCost(context, model.reduce_perf, model.elementwise_perf, perf, total));
  } else if (is_b64) {
    GELOGD("[ATT Reduce] ReduceApiPerf: branch RA-B64, node[%s].", nd.name.c_str());
    GE_ASSERT_SUCCESS(BuildRaB64Cost(context, model, perf, total));
  } else {
    GELOGD("[ATT Reduce] ReduceApiPerf: branch RA-normal, node[%s].", nd.name.c_str());
    GE_ASSERT_SUCCESS(BuildRaNormalCost(context, model, perf, total));
  }
  if (context.merge_mode != ReduceMergeMode::kNone) {
    Expr merge_cost = CreateExpr(0);
    GE_ASSERT_SUCCESS(BuildMergeCost(context, model.elementwise_perf, merge_cost));
    GELOGD("[ATT Reduce] ReduceApiPerf: merge_mode[%d], merge_size[%s], merge_times[%s], node[%s].",
           static_cast<int32_t>(context.merge_mode), context.merge_size.Str().get(), context.merge_times.Str().get(),
           nd.name.c_str());
    total = total + merge_cost;
  }
  total.Simplify();
  perf.pipe_res[PipeType::AIV_VEC] = total;
  GELOGD("[ATT Reduce] ReduceApiPerf: result[%s], node[%s].", total.Str().get(), nd.name.c_str());
  return ge::SUCCESS;
}

ge::Status ReduceMinPerf(const ReduceApiPerfContext &context, PerfOutputInfo &perf) {
  const ReduceOpCostModel model = {ascendcperf_v2::ReduceMinPerf, ascendcperf_v2::MinPerf, kReduceMin, kMin};
  return ReduceApiPerf(context, model, perf);
}

ge::Status ReduceMaxPerf(const ReduceApiPerfContext &context, PerfOutputInfo &perf) {
  const ReduceOpCostModel model = {ascendcperf_v2::ReduceMaxPerf, ascendcperf_v2::MaxPerf, kReduceMax, kMax};
  return ReduceApiPerf(context, model, perf);
}
}  // namespace ascendcapi_v2

namespace {
REGISTER_ASCENDC_EVAL_FUNC_TAG(kLoad, V2, LoadPerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kStore, V2, StorePerf);
REGISTER_ASCENDC_EVAL_FUNC_TAG(kNddma, V2, NddmaPerf);
}  // namespace
}  // namespace att
