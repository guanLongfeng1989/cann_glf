#pragma once
#include <string>
#include <vector>
#include "framework/test_result.h"

class TestReport {
public:
    void AddResult(const TestResult& result);
    void GenerateMarkdown(const std::string& outputPath) const;
    void GenerateJson(const std::string& outputPath) const;

private:
    std::vector<TestResult> results_;
};
