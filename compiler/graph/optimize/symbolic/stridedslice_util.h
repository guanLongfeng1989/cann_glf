/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AIR_CXX_COMPILER_GRAPH_OPTIMIZE_SYMBOLIC_STRIDEDSLICE_UTIL_H_
#define AIR_CXX_COMPILER_GRAPH_OPTIMIZE_SYMBOLIC_STRIDEDSLICE_UTIL_H_

#include <cstdint>
#include <utility>

namespace ge {
template <typename StridedSliceAttrT>
void HandleMaskConflict(StridedSliceAttrT &strided_slice_attr) {
  strided_slice_attr.new_axis_mask = static_cast<int64_t>((static_cast<uint64_t>(strided_slice_attr.new_axis_mask) &
                                                           static_cast<uint64_t>(strided_slice_attr.ellipsis_mask)) ^
                                                          static_cast<uint64_t>(strided_slice_attr.new_axis_mask));
  strided_slice_attr.shrink_axis_mask =
      static_cast<int64_t>((static_cast<uint64_t>(strided_slice_attr.shrink_axis_mask) &
                            static_cast<uint64_t>(strided_slice_attr.ellipsis_mask)) ^
                           static_cast<uint64_t>(strided_slice_attr.shrink_axis_mask));
  strided_slice_attr.shrink_axis_mask =
      static_cast<int64_t>((static_cast<uint64_t>(strided_slice_attr.shrink_axis_mask) &
                            static_cast<uint64_t>(strided_slice_attr.new_axis_mask)) ^
                           static_cast<uint64_t>(strided_slice_attr.shrink_axis_mask));
}

inline int64_t CountBitNum(const int64_t num) {
  int64_t count = 0L;
  for (uint64_t n = (num > 0) ? static_cast<uint64_t>(num) : 0ULL; n > 0; n >>= 1) {
    count += static_cast<int64_t>(n & 1ULL);
  }
  return count;
}

inline bool IsInEllipsisMaskRange(const std::pair<int64_t, int64_t> &ellipsis_mask_range, const int64_t pos) {
  return (pos >= ellipsis_mask_range.first) && (pos < ellipsis_mask_range.second);
}
}  // namespace ge

#endif  // AIR_CXX_COMPILER_GRAPH_OPTIMIZE_SYMBOLIC_STRIDEDSLICE_UTIL_H_
