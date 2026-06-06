/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_BUILD_STATE_H_
#define GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_BUILD_STATE_H_

#include "graph/build/input_h2d_overlap_plan_builder_internal.h"

namespace ge {
class InputH2DOverlapBuildState {
 public:
  void ClearPlanAndRegistry() {
    pre_serialize_plan = InputH2DOverlapPreSerializePlanDraft();
    wait_registry = InputH2DOverlapWaitRequestRegistryDraft();
  }

  InputH2DOverlapPreSerializePlanDraft pre_serialize_plan;
  InputH2DOverlapWaitRequestRegistryDraft wait_registry;
  bool force_finalize_required = false;
};
}  // namespace ge

#endif  // GE_GRAPH_BUILD_INPUT_H2D_OVERLAP_BUILD_STATE_H_
