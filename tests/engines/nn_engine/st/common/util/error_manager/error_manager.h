/* Copyright (C) 2018. Huawei Technologies Co., Ltd. All rights reserved.
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.
 * You may not use this file except in compliance with the License.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 */

#ifndef COMMON_UTIL_ERROR_MANAGER_ERROR_MANAGER_H_
#define COMMON_UTIL_ERROR_MANAGER_ERROR_MANAGER_H_

#include <map>
#include <string>
#include <vector>

class ErrorManager {
 public:
  static ErrorManager &GetInstance();

  const std::string &GetLogHeader();
  int Init(std::string path);
  int ReportErrMessage(std::string error_code, const std::map<std::string, std::string> &args_map);
  void ATCReportErrMessage(std::string error_code, const std::vector<std::string> &key,
                           const std::vector<std::string> &value);
  int OutputErrMessage(int handle);
  int ParseJsonFile(std::string path);
  int ReadJsonFile(const std::string &file_path, void *handle);

  std::string GetErrorMessage();
  bool is_init_;
  std::map<int, std::string> error_message_per_work_id_;
};

#endif  // COMMON_UTIL_ERROR_MANAGER_ERROR_MANAGER_H_
