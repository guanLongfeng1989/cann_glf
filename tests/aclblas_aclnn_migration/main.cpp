#include <iostream>
#include <sys/stat.h>
#include "framework/test_context.h"
#include "framework/test_report.h"
#include "testcases/gemm_test.h"
#include "testcases/gemv_test.h"
#include "testcases/handle_test.h"

static std::string GetDeviceName() {
    int64_t npuArch = 0;
    if (aclrtGetDeviceInfo(0, ACL_DEV_ATTR_NPU_ARCH, &npuArch) == ACL_SUCCESS) {
        return "Ascend 910B" + std::to_string(npuArch);
    }
    return "Ascend 910B";
}

static std::string GetCannVersion() {
    int32_t major = 0, minor = 0, patch = 0;
    if (aclrtGetVersion(&major, &minor, &patch) == ACL_SUCCESS) {
        return std::to_string(major) + "." + std::to_string(minor) + "." + std::to_string(patch);
    }
    return "Unknown";
}

int main() {
    std::cout << "ACLBLAS to ACLNN Migration Test" << std::endl;
    std::cout << "================================" << std::endl;

    TestContext ctx;
    std::string omPath = "gemm_om_output/op_models";  // ATC compiled OM model directory
    if (!ctx.Initialize(0, omPath.c_str())) {
        std::cerr << "Failed to initialize test context" << std::endl;
        return 1;
    }

    TestReport report;
    report.SetDeviceInfo(GetDeviceName(), GetCannVersion());

    std::vector<TestResult> allResults;

    // Run GEMM tests
    std::cout << "\n--- Running GEMM tests ---" << std::endl;
    auto gemmResults = RunGemmTests(ctx);
    for (auto& r : gemmResults) { report.AddResult(r); allResults.push_back(r); }

    // Run GEMV tests
    std::cout << "\n--- Running GEMV tests ---" << std::endl;
    auto gemvResults = RunGemvTests(ctx);
    for (auto& r : gemvResults) { report.AddResult(r); allResults.push_back(r); }

    // Run Handle tests
    std::cout << "\n--- Running Handle tests ---" << std::endl;
    auto handleResults = RunHandleTests(ctx);
    for (auto& r : handleResults) { report.AddResult(r); allResults.push_back(r); }

    // Print summary
    int total = static_cast<int>(allResults.size());
    int passed = 0;
    for (auto& r : allResults) { if (r.functionalPass) passed++; }
    std::cout << "\n================================" << std::endl;
    std::cout << "Total: " << total << ", Passed: " << passed
              << ", Failed: " << (total - passed) << std::endl;

    // Generate reports
    mkdir("results", 0755);
    report.GenerateMarkdown("results/test_report.md");
    report.GenerateJson("results/test_report.json");

    ctx.Cleanup();
    return 0;
}
