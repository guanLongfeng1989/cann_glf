/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it
 * under the terms of the GNU General Public License as published by the Free Software
 * Foundation; either version 2 of the License, or (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful, but WITHOUT ANY
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
 * PARTICULAR PURPOSE. See the GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License along with this
 * program; if not, write to the Free Software Foundation, Inc., 51 Franklin Street,
 * Fifth Floor, Boston, MA 02110-1301, USA.
 */

#ifndef OM2_UTILS_H
#define OM2_UTILS_H

#include <cstdlib>
#include <cstring>

namespace ge {
/**
 * @brief 检查是否启用 OM2 在线模式
 * @return true 如果环境变量 ENABLE_RUNTIME_OM2 设置为 "1"，否则返回 false
 *
 * 此函数每次调用都会读取环境变量 ENABLE_RUNTIME_OM2，支持动态切换模式。
 */
inline bool IsOm2OnlineMode() {
  const char *env = std::getenv("ENABLE_RUNTIME_OM2");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

}  // namespace ge

#endif  // OM2_UTILS_H
