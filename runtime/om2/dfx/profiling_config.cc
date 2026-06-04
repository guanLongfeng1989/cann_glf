/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/profiling_config.h"

namespace ge {
namespace dump {

ProfilingConfig &ProfilingConfig::Instance() {
  static ProfilingConfig instance;
  return instance;
}

Status ProfilingConfig::Enable(const ProfilingOptions &options) {
  const std::lock_guard<std::mutex> lock(mutex_);
  options_ = options;
  enabled_ = options_.task_time_enabled || options_.device_enabled;
  return SUCCESS;
}

void ProfilingConfig::Disable() {
  const std::lock_guard<std::mutex> lock(mutex_);
  options_ = ProfilingOptions{};
  enabled_ = false;
}

bool ProfilingConfig::IsTaskTimeEnabled() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return enabled_ && options_.task_time_enabled;
}

bool ProfilingConfig::IsDeviceEnabled() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return enabled_ && options_.device_enabled;
}

bool ProfilingConfig::IsEnabled() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return enabled_;
}

ProfilingOptions ProfilingConfig::GetOptions() const {
  const std::lock_guard<std::mutex> lock(mutex_);
  return options_;
}

}  // namespace dump
}  // namespace ge
