/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "framework/runtime/dump/profiling_callback_manager.h"

#include <mutex>
#include <string>

#include "framework/common/debug/ge_log.h"
#include "framework/runtime/dump/profiling_config.h"
#include "aprof_pub.h"

namespace ge {
rtError_t ProfCtrlHandle(const uint32_t ctrl_type, void *const ctrl_data, const uint32_t data_len);
namespace dump {
namespace {
constexpr uint32_t kOm2DfxModuleName = GE;
constexpr uint32_t kProfCommandStart = 1U;
constexpr uint32_t kProfCommandStop = 2U;
constexpr uint32_t kProfCommandFinalize = 3U;
constexpr uint32_t kMaxDevNum = 64U;
constexpr int32_t kRtError = -1;
const std::string kDeviceNums = "devNums";
const std::string kDeviceIdList = "devIdList";

std::string BuildDeviceIdList(const MsprofCommandHandle &command) {
  std::string device_ids;
  for (uint32_t i = 0U; i < command.devNums; ++i) {
    if (i != 0U) {
      device_ids.append(",");
    }
    device_ids.append(std::to_string(command.devIdList[i]));
  }
  return device_ids;
}

bool BuildProfilingOptions(const MsprofCommandHandle &command, ProfilingOptions &options) {
  if (command.devNums > kMaxDevNum) {
    GELOGE(PARAM_INVALID, "[Check][DeviceNums]Invalid profiling device num: %u", command.devNums);
    return false;
  }

  options.module = command.profSwitch;
  options.cache_flag = command.cacheFlag;
  options.model_load_enabled = ((command.profSwitch & PROF_MODEL_LOAD_MASK) != 0U);
  options.model_execute_enabled = ((command.profSwitch & PROF_MODEL_EXECUTE_MASK) != 0U);
  options.task_time_enabled = ((command.profSwitch & PROF_TASK_TIME_MASK) != 0U);
  options.task_time_l1_enabled = ((command.profSwitch & PROF_TASK_TIME_L1_MASK) != 0U);
  options.op_detail_enabled = ((command.profSwitch & PROF_OP_DETAIL_MASK) != 0U);
  options.device_enabled = options.task_time_l1_enabled;
  for (uint32_t i = 0U; i < command.devNums; ++i) {
    options.device_list.emplace_back(command.devIdList[i]);
  }
  options.config_params[kDeviceNums] = std::to_string(command.devNums);
  options.config_params[kDeviceIdList] = BuildDeviceIdList(command);
  return true;
}
}  // namespace

ProfilingCallbackManager &ProfilingCallbackManager::GetInstance() {
  static ProfilingCallbackManager instance;
  return instance;
}

Status ProfilingCallbackManager::GlobalInit() {
  return RegisterCtrlCallback();
}

Status ProfilingCallbackManager::RegisterCtrlCallback() {
  static std::mutex register_mutex;
  static bool callback_registered = false;
  const std::lock_guard<std::mutex> lock(register_mutex);
  if (callback_registered) {
    GELOGD("Profiling callback already registered for module_id: %u", kOm2DfxModuleName);
    return SUCCESS;
  }

  GELOGD("Start registering GE profiling callback, module_id=%u", kOm2DfxModuleName);
  const int32_t ret = MsprofRegisterCallback(kOm2DfxModuleName, ProfilingCtrlCallback);
  if (ret != MSPROF_ERROR_NONE) {
    GELOGE(INTERNAL_ERROR, "[Register][ProfilingCallback]Failed to register profiling callback, ret=%d", ret);
    return INTERNAL_ERROR;
  }
  callback_registered = true;
  GELOGI("Register profiling callback successfully for module_id: %u", kOm2DfxModuleName);
  return SUCCESS;
}

rtError_t ProfilingCallbackManager::ProfilingCtrlCallback(const uint32_t ctrl_type, void *const ctrl_data,
                                                          const uint32_t data_len) {
  GELOGD("Receive GE profiling ctrl callback, ctrl_type=%u, ctrl_data=%p, data_len=%u", ctrl_type, ctrl_data,
         data_len);
  if ((ctrl_data == nullptr) || (data_len == 0U)) {
    GELOGE(PARAM_INVALID, "[Check][ProfilingCallback]Invalid ctrl data.");
    return static_cast<rtError_t>(kRtError);
  }
  if ((ctrl_type == RT_PROF_CTRL_SWITCH) && (data_len < sizeof(MsprofCommandHandle))) {
    GELOGE(PARAM_INVALID, "[Check][ProfilingCallback]Invalid ctrl data length: %u", data_len);
    return static_cast<rtError_t>(kRtError);
  }

  const rtError_t om1_ret = ge::ProfCtrlHandle(ctrl_type, ctrl_data, data_len);
  if (ctrl_type != RT_PROF_CTRL_SWITCH) {
    return om1_ret;
  }

  const rtError_t om2_ret = GetInstance().HandleCtrlSwitch(ctrl_data, data_len);
  return (om1_ret == RT_ERROR_NONE) ? om2_ret : om1_ret;
}

rtError_t ProfilingCallbackManager::HandleCtrlSwitch(const void *ctrl_data, uint32_t data_len) const {
  if (data_len < sizeof(MsprofCommandHandle)) {
    GELOGE(PARAM_INVALID, "[Check][ProfilingCallback]Invalid ctrl data length: %u", data_len);
    return static_cast<rtError_t>(kRtError);
  }

  const auto *command = static_cast<const MsprofCommandHandle *>(ctrl_data);
  GELOGD("Handle OM2 profiling command, type=%u, prof_switch=%llu, cache_flag=%u, dev_num=%u", command->type,
         static_cast<unsigned long long>(command->profSwitch), command->cacheFlag, command->devNums);
  if (command->type == kProfCommandStart) {
    ProfilingOptions options;
    if (!BuildProfilingOptions(*command, options)) {
      return static_cast<rtError_t>(kRtError);
    }
    GELOGD("Start OM2 profiling, model_load=%u, model_execute=%u, task_time=%u, task_time_l1=%u, op_detail=%u, "
           "device=%u, device_ids=%s", options.model_load_enabled, options.model_execute_enabled,
           options.task_time_enabled, options.task_time_l1_enabled, options.op_detail_enabled, options.device_enabled,
           options.config_params[kDeviceIdList].c_str());
    const Status ret = ProfilingConfig::Instance().Enable(options);
    GELOGD("Start OM2 profiling result, ret=%u", ret);
    return (ret == SUCCESS) ? RT_ERROR_NONE : static_cast<rtError_t>(kRtError);
  }

  if (command->type == kProfCommandStop) {
    GELOGD("Stop OM2 profiling");
    ProfilingConfig::Instance().Disable();
    return RT_ERROR_NONE;
  }

  if (command->type == kProfCommandFinalize) {
    GELOGD("Finalize OM2 profiling");
    ProfilingConfig::Instance().Disable();
    return RT_ERROR_NONE;
  }

  GELOGD("Skip OM2 profiling command type: %u (init/subscribe/cancel/etc. handled by OM1)", command->type);
  return RT_ERROR_NONE;
}

}  // namespace dump
}  // namespace ge
