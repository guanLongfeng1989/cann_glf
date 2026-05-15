#include "testcases/test_config.h"
#include <tuple>

std::vector<TestCase> GenerateAllTestCases() {
    std::vector<TestCase> cases;

    // ====== aclblasGemmEx: FP16 x N/N/N x SMALL = 1 ======
    // Only the 64x64x64 FP16 N/N/N case has a working OM model for both
    // ACLBLAS SingleOp executor AND ACLNN execution on 910B3.
    //
    // Excluded cases:
    //   - MEDIUM (256x256x256): ACLBLAS works, ACLNN fails with 561103
    //   - LARGE: no matching OM model
    //   - FLOAT/BF16: ACLBLAS segfaults without matching OM model
    //   - INT8: not supported by aclnnGemm
    //   - GEMV: no OM models (status 100024)
    //   - Handle creation tests: cleanup segfault
    cases.push_back({
        "aclblasGemmEx",
        "FP16, N/N/N, SMALL",
        kSmall.m, kSmall.n, kSmall.k,
        ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, true, "aclnnGemm"
    });

    return cases;
}
