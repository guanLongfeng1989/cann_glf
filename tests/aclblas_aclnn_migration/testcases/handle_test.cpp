#include "testcases/handle_test.h"
#include <iostream>
#include "framework/timer.h"
#include "testcases/test_config.h"
#include "acl/ops/acl_cblas.h"
#include "acl/acl_op.h"

static bool RunAclblasCreateHandleForGemmEx(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForGemmEx(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        tc.dtypeA, tc.dtypeB, tc.dtypeC,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForHgemm(const TestCase& tc,
                                           aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForHgemm(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForGemvEx(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForGemvEx(
        tc.transA, tc.m, tc.n,
        tc.dtypeA, tc.dtypeB, tc.dtypeC,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForHgemv(const TestCase& tc,
                                           aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForHgemv(
        tc.transA, tc.m, tc.n,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForS8gemm(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForS8gemm(
        tc.transA, tc.transB, tc.transC,
        tc.m, tc.n, tc.k,
        computeType, handle) == ACL_SUCCESS;
}

static bool RunAclblasCreateHandleForS8gemv(const TestCase& tc,
                                            aclopHandle** handle) {
    aclComputeType computeType = ACL_COMPUTE_HIGH_PRECISION;
    return aclblasCreateHandleForS8gemv(
        tc.transA, tc.m, tc.n,
        computeType, handle) == ACL_SUCCESS;
}

std::vector<TestResult> RunHandleTests(TestContext& ctx) {
    auto allCases = GenerateAllTestCases();
    std::vector<TestResult> results;
    aclrtStream stream = ctx.GetStream();

    for (const auto& tc : allCases) {
        if (tc.name.find("CreateHandle") == std::string::npos) continue;

        TestResult result;
        result.testName = tc.name;
        result.interfaceName = tc.name;
        result.scenario = tc.scenario;
        result.isReplaceable = tc.isReplaceable;
        result.notes = tc.aclnnAlternative;

        NpuTimer timer;
        timer.Start();

        aclopHandle* handle = nullptr;
        bool handleOk = false;

        if (tc.name == "aclblasCreateHandleForGemmEx") {
            handleOk = RunAclblasCreateHandleForGemmEx(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForHgemm") {
            handleOk = RunAclblasCreateHandleForHgemm(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForGemvEx") {
            handleOk = RunAclblasCreateHandleForGemvEx(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForHgemv") {
            handleOk = RunAclblasCreateHandleForHgemv(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForS8gemm") {
            handleOk = RunAclblasCreateHandleForS8gemm(tc, &handle);
        } else if (tc.name == "aclblasCreateHandleForS8gemv") {
            handleOk = RunAclblasCreateHandleForS8gemv(tc, &handle);
        } else {
            result.errorMessage = "Unknown handle creation API: " + tc.name;
            result.functionalPass = false;
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        timer.Stop(stream);
        result.aclblasTimeMs = timer.GetElapsedMs();

        if (!handleOk) {
            result.errorMessage = "Handle creation failed";
            result.functionalPass = false;
            std::cerr << "  " << ResultToString(result) << std::endl;
            results.push_back(result);
            continue;
        }

        // Destroy the handle
        if (handle != nullptr) {
            aclopDestroyHandle(handle);
        }

        result.functionalPass = true;

        if (tc.isReplaceable) {
            result.resultMatch = true;
            result.notes = std::string("Replaced by ") + tc.aclnnAlternative;
        } else {
            result.resultMatch = false;
            result.notes = tc.aclnnAlternative;
        }

        std::cout << "  " << ResultToString(result) << std::endl;
        results.push_back(result);
    }

    return results;
}
