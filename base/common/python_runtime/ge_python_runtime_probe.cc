/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "common/python_runtime/ge_python_runtime_probe.h"

#include <cstdio>
#include <dlfcn.h>
#include <string>

#include "framework/common/debug/ge_log.h"
#include "graph/utils/file_utils.h"

namespace ge {
namespace {
constexpr const char *kPythonRuntimeProbeScript =
    " -c \"import sys; print('cp%d%d' % sys.version_info[:2]); print(sys.version.split()[0])\" 2>/dev/null";
constexpr const char *kLibpythonProbeScript =
    " -c \"import os, sysconfig\n"
    "version = sysconfig.get_config_var('VERSION') or ''\n"
    "libdir = sysconfig.get_config_var('LIBDIR') or ''\n"
    "candidates = [sysconfig.get_config_var('LDLIBRARY'), sysconfig.get_config_var('INSTSONAME'), "
    "sysconfig.get_config_var('LIBRARY')]\n"
    "candidates.extend([('libpython%s.so.1.0' % version) if version else '', "
    "('libpython%s.so' % version) if version else ''])\n"
    "seen = []\n"
    "for item in candidates:\n"
    "    if item and item not in seen:\n"
    "        seen.append(item)\n"
    "for item in seen:\n"
    "    if '.so' not in item:\n"
    "        continue\n"
    "    path = os.path.join(libdir, item) if libdir else ''\n"
    "    if path and os.path.exists(path):\n"
    "        print(path)\n"
    "        break\" 2>/dev/null";
constexpr int kOpenFlags = RTLD_NOW | RTLD_GLOBAL;

std::string FirstLine(const std::string &text) {
  const auto pos = text.find('\n');
  if (pos == std::string::npos) {
    return text;
  }
  return text.substr(0U, pos);
}

std::string SecondLine(const std::string &text) {
  const auto first_newline = text.find('\n');
  if (first_newline == std::string::npos) {
    return "";
  }
  const auto start = first_newline + 1U;
  const auto second_newline = text.find('\n', start);
  if (second_newline == std::string::npos) {
    return text.substr(start);
  }
  return text.substr(start, second_newline - start);
}

bool ReadCommandOutput(const std::string &command, std::string &output) {
  FILE *fp = popen(command.c_str(), "r");
  if (fp == nullptr) {
    return false;
  }
  char buffer[256] = {0};
  while (fgets(buffer, sizeof(buffer), fp) != nullptr) {
    output += buffer;
  }
  const auto ret = pclose(fp);
  return (ret == 0) && (!output.empty());
}

bool ProbePythonRuntimeFromCommand(const char *python_command, GePythonProbeResult &result) {
  if ((python_command == nullptr) || (python_command[0] == '\0')) {
    return false;
  }
  std::string output;
  if (!ReadCommandOutput(std::string(python_command) + kPythonRuntimeProbeScript, output)) {
    return false;
  }
  const auto python_tag = FirstLine(output);
  if (python_tag.empty()) {
    return false;
  }
  result.python_command = python_command;
  result.python_tag = python_tag;
  result.version = SecondLine(output);
  return true;
}

std::string ResolveLibpythonPathFromCommand(const std::string &python_command) {
  if (python_command.empty()) {
    return "";
  }
  std::string output;
  if (!ReadCommandOutput(python_command + kLibpythonProbeScript, output)) {
    return "";
  }
  const auto libpython_path = FirstLine(output);
  if (libpython_path.empty()) {
    return "";
  }
  const auto real_path = RealPath(libpython_path.c_str());
  return real_path.empty() ? libpython_path : real_path;
}
}  // namespace

bool GePythonRuntimeProbe::ProbeTargetRuntime(GePythonProbeResult &result) {
  for (const char *candidate : {"python3", "python"}) {
    GePythonProbeResult probed;
    if (!ProbePythonRuntimeFromCommand(candidate, probed)) {
      continue;
    }
    probed.libpython_path = ResolveLibpythonPathFromCommand(probed.python_command);
    if (probed.libpython_path.empty()) {
      GELOGW("[GePythonRuntime] Skip python command[%s] because libpython path is unresolved.",
             probed.python_command.c_str());
      continue;
    }
    result = probed;
    return true;
  }
  return false;
}

bool GePythonRuntimeProbe::EnsureLibpythonLoaded(void **handle) {
  if (handle == nullptr) {
    return false;
  }
  if (*handle != nullptr) {
    return true;
  }

  GePythonProbeResult probe_result;
  if (!ProbeTargetRuntime(probe_result)) {
    GELOGE(FAILED, "[GePythonRuntime] Probe target python runtime failed.");
    return false;
  }

  *handle = dlopen(probe_result.libpython_path.c_str(), kOpenFlags);
  if (*handle == nullptr) {
    GELOGE(FAILED, "[GePythonRuntime] dlopen libpython[%s] failed: %s.", probe_result.libpython_path.c_str(),
           dlerror());
    return false;
  }
  GELOGI("[GePythonRuntime] Loaded libpython[%s] for python tag[%s].", probe_result.libpython_path.c_str(),
         probe_result.python_tag.c_str());
  return true;
}

}  // namespace ge
