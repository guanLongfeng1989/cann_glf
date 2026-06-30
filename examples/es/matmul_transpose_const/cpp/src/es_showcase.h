/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SAMPLES_ES_MATMUL_TRANSPOSE_CONST_ES_SHOWCASE_H_
#define SAMPLES_ES_MATMUL_TRANSPOSE_CONST_ES_SHOWCASE_H_

#include <cstddef>
#include <memory>

#include "graph/graph.h"

namespace es_showcase {
std::unique_ptr<ge::Graph> MakeMatmulTransposeConstGraphBeforePass();
std::unique_ptr<ge::Graph> MakeMatmulTransposeConstGraphAfterPass();
void DumpMatmulTransposeConstGraphs();
int BenchmarkMatmulTransposeConst(size_t repeat_count, size_t warmup_count);
}  // namespace es_showcase

#endif  // SAMPLES_ES_MATMUL_TRANSPOSE_CONST_ES_SHOWCASE_H_
