/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_RUNTIME_TS_MEM_TYPE_H_
#define GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_RUNTIME_TS_MEM_TYPE_H_

#include <cstdint>

typedef enum tagRtMemRequestFeature {
  MEM_REQUEST_FEATURE_DEFAULT = 0,
  MEM_REQUEST_FEATURE_OPP,
  MEM_REQUEST_FEATURE_RESERVED
} rtMemRequestFeature_t;

extern "C" uint32_t rtGetTsMemType(rtMemRequestFeature_t featureType, uint32_t memSize);

#endif  // GE_RUNTIME_V1_GRAPH_LOAD_MODEL_MANAGER_RUNTIME_TS_MEM_TYPE_H_
