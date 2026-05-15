/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef __ASCENDC_API_REGBASE_FMOD_H__
#define __ASCENDC_API_REGBASE_FMOD_H__

/**
 * Wrapper function for Fmod with parameter order compatible with BinaryTmpApiCall
 * BinaryTmpApiCall format: ApiName(dst, src1, src2, size, tmp_buf)
 * Native Fmod format: Fmod(dst, src1, src2, tmp_buf, size) - tmp_buf before size
 */

template <typename T>
__aicore__ inline void FmodExtend(const AscendC::LocalTensor<T> &dst, const AscendC::LocalTensor<T> &src1,
                                  const AscendC::LocalTensor<T> &src2, const uint32_t size,
                                  AscendC::LocalTensor<uint8_t> &tmp_buf) {
  src1.SetSize(size);
  src2.SetSize(size);
  AscendC::Fmod(dst, src1, src2, tmp_buf, size);
}

#endif  // __ASCENDC_API_REGBASE_FMOD_H__