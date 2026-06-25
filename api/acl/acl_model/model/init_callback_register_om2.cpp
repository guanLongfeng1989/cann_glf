/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of 
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, 
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "acl/acl_rt.h"
#include "framework/runtime/dump/dfx_interface.h"
#include "mmpa/mmpa_api.h"
#include "log_inner.h"


namespace acl {
namespace {
constexpr char kOm2DfxSoName[] = "libom2_dfx.so";

// 进程级保留 libom2_dfx.so 句柄，使其全局符号可供 OM2 生成 so 的弱符号解析，
// 并在析构时统一释放。
void *g_om2DfxHandle = nullptr;
}  // namespace

aclError Om2DumpInitCallbackFunc(const char *configStr, size_t len, void *userData)
{
    (void)configStr;
    (void)len;
    (void)userData;
    ACL_LOG_INFO("start to enter Om2DumpInitCallbackFunc");
    // DFX 能力已拆分到独立的 libom2_dfx.so，通过 dlopen 按需加载；缺失时降级关闭 DFX，不影响模型执行。
    if (g_om2DfxHandle == nullptr) {
        const int32_t openFlag = static_cast<int32_t>(static_cast<uint32_t>(MMPA_RTLD_NOW) |
                                                      static_cast<uint32_t>(MMPA_RTLD_GLOBAL));
        g_om2DfxHandle = mmDlopen(kOm2DfxSoName, openFlag);
        if (g_om2DfxHandle == nullptr) {
            ACL_LOG_WARN("dlopen %s failed, om2 dfx is disabled, error=%s", kOm2DfxSoName, mmDlerror());
            return ACL_SUCCESS;
        }
    }
    const auto initFunc = reinterpret_cast<ge::dump::InitDfxGlobalFunc>(mmDlsym(g_om2DfxHandle, "InitDfxGlobal"));
    if (initFunc == nullptr) {
        ACL_LOG_WARN("dlsym InitDfxGlobal from %s failed, om2 dfx is disabled, error=%s",
                     kOm2DfxSoName, mmDlerror());
        return ACL_SUCCESS;
    }
    const int32_t geRet = initFunc();
    ACL_REQUIRES_CALL_GE_OK(static_cast<ge::Status>(geRet), "[Init][Om2Dump]init om2 dump failed, ge errorCode = %d",
                            geRet);
    return ACL_SUCCESS;
}
__attribute__((constructor)) aclError RegOm2DumpInitCallback()
{
    return aclInitCallbackRegister(ACL_REG_TYPE_OTHER, &Om2DumpInitCallbackFunc, nullptr);
}
__attribute__((destructor)) aclError UnRegOm2DumpInitCallback()
{
    const aclError ret = aclInitCallbackUnRegister(ACL_REG_TYPE_OTHER, &Om2DumpInitCallbackFunc);
    if (g_om2DfxHandle != nullptr) {
        (void)mmDlclose(g_om2DfxHandle);
        g_om2DfxHandle = nullptr;
    }
    return ret;
}

}
