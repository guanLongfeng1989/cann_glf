/**
* Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef RANDOM_INPUT_DATA_GENERATOR_H
#define RANDOM_INPUT_DATA_GENERATOR_H

#include <acl.h>
#include <map>
#include <string>
#include <vector>
#include <random>
#include "ge/ge_api.h"

namespace gerec {
ge::Status GenRandomDataForHostTensor(gert::Tensor &tensor);
ge::Status ConstructHostTensor(const gert::StorageShape &shape, gert::Tensor &tensor);
ge::Status AllocateBufferForHostTensor(gert::Tensor &tensor);
void PrintTensorData(gert::Tensor &tensor);
}
#endif // RANDOM_INPUT_DATA_GENERATOR_H