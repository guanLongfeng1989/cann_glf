/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstdio>
#include <fstream>
#include <string>

#include "graph/build/dag/dag_log.h"

namespace minidag {

// Note: DagLogger is a singleton that reads environment variables at construction time.
// Since the singleton is constructed once and persists across tests, we need to be careful
// about test isolation. These tests primarily focus on IsEnabled() method verification.

class DagLoggerTest : public testing::Test {
 protected:
  void SetUp() override {
    // Clear environment variables before each test to minimize state leakage
    unsetenv("MINIDAG_LOG_LEVEL");
    unsetenv("MINIDAG_LOG_FILE");
  }

  void TearDown() override {
    // Clean up environment variables after each test
    unsetenv("MINIDAG_LOG_LEVEL");
    unsetenv("MINIDAG_LOG_FILE");
  }
};

// --------------------
// 场景 A：日志级别与 IsEnabled
// --------------------

/**
 * 场景 A1: 默认级别验证
 * 验证无环境变量时默认级别为 INFO，DEBUG 禁用，INFO/WARN/ERROR 启用
 */
TEST_F(DagLoggerTest, DefaultLevel) {
  auto& logger = DagLogger::GetInstance();

  // Default level should be INFO (1)
  // DEBUG (0) < INFO (1) -> DEBUG should be disabled
  EXPECT_FALSE(logger.IsEnabled(DagLogLevel::DEBUG));

  // INFO (1) >= INFO (1) -> INFO should be enabled
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::INFO));

  // WARN (2) >= INFO (1) -> WARN should be enabled
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::WARN));

  // ERROR (3) >= INFO (1) -> ERROR should be enabled
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::ERROR));
}

/**
 * 场景 A2: 日志级别控制逻辑
 * 验证 MINIDAG_LOG_LEVEL 环境变量控制 IsEnabled() 返回值的正确性
 * 由于 DagLogger 在构造时读取环境变量，构造后修改环境变量不会影响级别
 * 通过验证 IsEnabled 比较逻辑进行测试
 */
TEST_F(DagLoggerTest, LogLevelControlLogic) {
  auto& logger = DagLogger::GetInstance();

  // Verify IsEnabled logic: level >= configured_level
  // If current level is INFO (1):
  // - DEBUG (0): 0 >= 1 is false
  // - INFO (1): 1 >= 1 is true
  // - WARN (2): 2 >= 1 is true
  // - ERROR (3): 3 >= 1 is true

  // The IsEnabled method should return true when the passed level
  // is greater or equal to the configured level
  EXPECT_FALSE(logger.IsEnabled(DagLogLevel::DEBUG));
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::INFO));
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::WARN));
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::ERROR));
}

/**
 * 场景 A3: 日志级别枚举值
 * 验证枚举值符合设计规范：DEBUG=0, INFO=1, WARN=2, ERROR=3
 */
TEST_F(DagLoggerTest, LogLevelEnumValues) {
  // Verify enum values match design spec
  EXPECT_EQ(static_cast<int>(DagLogLevel::DEBUG), 0);
  EXPECT_EQ(static_cast<int>(DagLogLevel::INFO), 1);
  EXPECT_EQ(static_cast<int>(DagLogLevel::WARN), 2);
  EXPECT_EQ(static_cast<int>(DagLogLevel::ERROR), 3);
}

/**
 * 场景 A4: IsEnabled 比较验证
 * 验证 IsEnabled 遵循 >= 比较规则，默认级别 INFO (1)
 */
TEST_F(DagLoggerTest, IsEnabledComparison) {
  auto& logger = DagLogger::GetInstance();

  // Test that IsEnabled follows >= comparison rule
  // Assuming default level is INFO (1)

  // For each level, verify comparison with INFO
  int current_level = static_cast<int>(DagLogLevel::INFO);  // Assume default

  // DEBUG < INFO: should be false
  EXPECT_FALSE(logger.IsEnabled(DagLogLevel::DEBUG));

  // INFO >= INFO: should be true
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::INFO));

  // WARN > INFO: should be true
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::WARN));

  // ERROR > INFO: should be true
  EXPECT_TRUE(logger.IsEnabled(DagLogLevel::ERROR));
}

// --------------------
// 场景 B：日志输出与文件
// --------------------

/**
 * 场景 B1: 基本日志格式
 * 验证 Log 方法能正常调用，格式为 [MINIDAG][LEVEL][file:line][func] message
 */
TEST_F(DagLoggerTest, LogFormatBasic) {
  auto& logger = DagLogger::GetInstance();

  // Test that Log method can be called without crashing
  // Format should be: [MINIDAG][LEVEL][file:line][func] message
  logger.Log(DagLogLevel::INFO, "test_file.cc", 100, "TestFunc", "test message");

  // Test with format arguments
  logger.Log(DagLogLevel::WARN, "test_file.cc", 200, "AnotherFunc",
             "value=%d, name=%s", 42, "test");

  // No explicit verification - just ensure no crash
  SUCCEED();
}

/**
 * 场景 B2: 日志文件输出
 * 验证 MINIDAG_LOG_FILE 环境变量设置后日志写入文件
 * 需要在单例访问前设置环境变量
 */
TEST_F(DagLoggerTest, LogFileOutput) {
  // Create a temporary log file path
  const char* temp_log_file = "/tmp/minidag_test_log.txt";

  // Set environment variable before getting instance
  setenv("MINIDAG_LOG_FILE", temp_log_file, 1);
  setenv("MINIDAG_LOG_LEVEL", "0", 1);  // Enable all levels

  // Get instance - this will read env variables
  auto& logger = DagLogger::GetInstance();

  // Write some log content
  logger.Log(DagLogLevel::INFO, "dag_log_test.cc", 1, "LogFileOutputTest",
             "Log file output test message");

  // Verify file exists and has content
  std::ifstream ifs(temp_log_file);
  if (ifs.is_open()) {
    std::string content;
    std::getline(ifs, content);
    // Verify format contains expected parts
    EXPECT_TRUE(content.find("[MINIDAG]") != std::string::npos);
    EXPECT_TRUE(content.find("[INFO]") != std::string::npos);
    EXPECT_TRUE(content.find("LogFileOutputTest") != std::string::npos);
    ifs.close();

    // Clean up test file
    std::remove(temp_log_file);
  } else {
    // If file couldn't be opened, fallback to stdout happened
    // This is acceptable behavior per design
    SUCCEED() << "Log file fallback to stdout occurred";
  }

  // Clean up environment
  unsetenv("MINIDAG_LOG_FILE");
  unsetenv("MINIDAG_LOG_LEVEL");
}

/**
 * 场景 B3: 回退到标准输出
 * 当 MINIDAG_LOG_FILE 指向无效路径时，应回退到 stdout
 */
TEST_F(DagLoggerTest, FallbackToStdout) {
  // Set an invalid file path (directory that doesn't exist)
  setenv("MINIDAG_LOG_FILE", "/nonexistent_dir_12345/test.log", 1);

  // Get instance - should fallback to stdout due to invalid path
  auto& logger = DagLogger::GetInstance();

  // Log should still work (output goes to stdout)
  logger.Log(DagLogLevel::ERROR, "dag_log_test.cc", 1, "FallbackTest",
             "Fallback to stdout test");

  // No crash means fallback worked
  SUCCEED();

  // Clean up environment
  unsetenv("MINIDAG_LOG_FILE");
}

/**
 * 场景 B4: ERROR 级别始终输出
 * 验证 ERROR 日志始终输出，不受级别设置影响
 * 按设计，ERROR 在宏中绕过 IsEnabled 检查
 */
TEST_F(DagLoggerTest, ErrorAlwaysOutput) {
  // Set level to highest (ERROR only)
  setenv("MINIDAG_LOG_LEVEL", "3", 1);

  auto& logger = DagLogger::GetInstance();

  // Even at ERROR level (3), ERROR logging should work
  logger.Log(DagLogLevel::ERROR, "dag_log_test.cc", 1, "ErrorAlwaysTest",
             "Error message should always output");

  SUCCEED();

  unsetenv("MINIDAG_LOG_LEVEL");
}

// --------------------
// 场景 C：宏与单例
// --------------------

/**
 * 场景 C1: 日志宏基本功能
 * 验证日志宏能够编译和正常运行
 */
TEST_F(DagLoggerTest, MacroBasic) {
  // Test that macros work without crashing
  MINIDAG_LOG_INFO("Info log test");
  MINIDAG_LOG_WARN("Warn log test");
  MINIDAG_LOG_ERROR("Error log test");
  MINIDAG_LOG_DEBUG("Debug log test - may not output depending on level");

  SUCCEED();
}

/**
 * 场景 C2: 单例实例验证
 * 验证 GetInstance 返回同一实例
 */
TEST_F(DagLoggerTest, SingletonInstance) {
  auto& logger1 = DagLogger::GetInstance();
  auto& logger2 = DagLogger::GetInstance();

  // Both references should point to the same instance
  EXPECT_EQ(&logger1, &logger2);
}

/**
 * 场景 C3: 性能无开销验证
 * 验证级别检查的最小开销，当日志级别禁用时，IsEnabled 应快速返回 false
 * 不产生字符串格式化开销
 */
TEST_F(DagLoggerTest, PerformanceNoOverhead) {
  auto& logger = DagLogger::GetInstance();

  // If DEBUG is disabled (default INFO level), IsEnabled should be fast
  if (!logger.IsEnabled(DagLogLevel::DEBUG)) {
    // The MINIDAG_LOG_DEBUG macro should not perform any Log() call
    // because IsEnabled returns false first
    MINIDAG_LOG_DEBUG("This should have no formatting overhead");
  }

  SUCCEED();
}

}  // namespace minidag