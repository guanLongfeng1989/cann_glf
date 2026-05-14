#include "testcases/test_config.h"
#include <tuple>

std::vector<TestCase> GenerateAllTestCases() {
    std::vector<TestCase> cases;

    // ====== aclblasGemmEx: FP16 x (N,N,N / T,T,N / N,NZ,N) x (SMALL, MEDIUM) = 6 ======
    auto gemmExTrans = std::vector<std::tuple<aclTransType, aclTransType, aclTransType, const char*>>{
        {ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N, "N/N/N"},
        {ACL_TRANS_T, ACL_TRANS_T, ACL_TRANS_N, "T/T/N"},
        {ACL_TRANS_N, ACL_TRANS_NZ, ACL_TRANS_N, "N/NZ/N"}
    };
    for (auto& trans : gemmExTrans) {
        for (auto sz : {kSmall, kMedium}) {
            cases.push_back({
                "aclblasGemmEx",
                std::string("FP16, ") + std::get<3>(trans) + ", " + sz.name,
                sz.m, sz.n, sz.k,
                ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                std::get<0>(trans), std::get<1>(trans), std::get<2>(trans),
                1.0, 0.0, true, "aclnnGemm"
            });
        }
    }

    // ====== aclblasGemmEx: FLOAT x N/N/N x (SMALL, MEDIUM) = 2 ======
    for (auto sz : {kSmall, kMedium}) {
        cases.push_back({
            "aclblasGemmEx",
            std::string("FLOAT, N/N/N, ") + sz.name,
            sz.m, sz.n, sz.k,
            ACL_FLOAT, ACL_FLOAT, ACL_FLOAT,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemm"
        });
    }

    // ====== aclblasGemmEx: BF16 x N/N/N x (SMALL, MEDIUM) = 2 ======
    for (auto sz : {kSmall, kMedium}) {
        cases.push_back({
            "aclblasGemmEx",
            std::string("BF16, N/N/N, ") + sz.name,
            sz.m, sz.n, sz.k,
            ACL_BF16, ACL_BF16, ACL_BF16,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemm"
        });
    }

    // ====== aclblasGemmEx: FP16 x N/N/N x LARGE = 1 ======
    cases.push_back({
        "aclblasGemmEx",
        "FP16, N/N/N, LARGE",
        kLarge.m, kLarge.n, kLarge.k,
        ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, true, "aclnnGemm"
    });

    // ====== aclblasCreateHandleForGemmEx: FP16 x N x SMALL = 2 ======
    for (int i = 0; i < 2; ++i) {
        cases.push_back({
            "aclblasCreateHandleForGemmEx",
            std::string("FP16, N/N/N, SMALL #") + std::to_string(i),
            kSmall.m, kSmall.n, kSmall.k,
            ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemm"
        });
    }

    // ====== aclblasHgemm: FP16 x (N,N / T,T) x (SMALL, MEDIUM) = 4 ======
    auto hgemmTrans = std::vector<std::tuple<aclTransType, aclTransType, const char*>>{
        {ACL_TRANS_N, ACL_TRANS_N, "N/N"},
        {ACL_TRANS_T, ACL_TRANS_T, "T/T"}
    };
    for (auto& trans : hgemmTrans) {
        for (auto sz : {kSmall, kMedium}) {
            cases.push_back({
                "aclblasHgemm",
                std::string("FP16, ") + std::get<2>(trans) + ", " + sz.name,
                sz.m, sz.n, sz.k,
                ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                std::get<0>(trans), std::get<1>(trans), ACL_TRANS_N,
                1.0, 0.0, true, "aclnnGemm"
            });
        }
    }

    // ====== aclblasCreateHandleForHgemm: FP16 x N x SMALL = 2 ======
    for (int i = 0; i < 2; ++i) {
        cases.push_back({
            "aclblasCreateHandleForHgemm",
            std::string("FP16, N/N, SMALL #") + std::to_string(i),
            kSmall.m, kSmall.n, kSmall.k,
            ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemm"
        });
    }

    // ====== aclblasS8gemm: INT8 x N x SMALL = 1 ======
    cases.push_back({
        "aclblasS8gemm",
        "INT8, N/N/N, SMALL",
        kSmall.m, kSmall.n, kSmall.k,
        ACL_INT8, ACL_INT8, ACL_INT32,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, false, "N/A (aclnnGemm does not support INT8)"
    });

    // ====== aclblasCreateHandleForS8gemm: INT8 x N x SMALL = 1 ======
    cases.push_back({
        "aclblasCreateHandleForS8gemm",
        "INT8, N/N/N, SMALL",
        kSmall.m, kSmall.n, kSmall.k,
        ACL_INT8, ACL_INT8, ACL_INT32,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, false, "N/A (aclnnGemm does not support INT8)"
    });

    // ====== aclblasGemvEx: FP16 x (N, T) x (SMALL, MEDIUM) = 4 ======
    auto gemvTrans = std::vector<std::tuple<aclTransType, const char*>>{
        {ACL_TRANS_N, "N"},
        {ACL_TRANS_T, "T"}
    };
    for (auto& trans : gemvTrans) {
        for (auto sz : {kSmall, kMedium}) {
            cases.push_back({
                "aclblasGemvEx",
                std::string("FP16, ") + std::get<1>(trans) + ", " + sz.name,
                sz.m, sz.n, sz.k,
                ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                std::get<0>(trans), ACL_TRANS_N, ACL_TRANS_N,
                1.0, 0.0, true, "aclnnGemv"
            });
        }
    }

    // ====== aclblasCreateHandleForGemvEx: FP16 x N x SMALL = 2 ======
    for (int i = 0; i < 2; ++i) {
        cases.push_back({
            "aclblasCreateHandleForGemvEx",
            std::string("FP16, N, SMALL #") + std::to_string(i),
            kSmall.m, kSmall.n, kSmall.k,
            ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemv"
        });
    }

    // ====== aclblasHgemv: FP16 x (N, T) x (SMALL, MEDIUM) = 4 ======
    for (auto& trans : gemvTrans) {
        for (auto sz : {kSmall, kMedium}) {
            cases.push_back({
                "aclblasHgemv",
                std::string("FP16, ") + std::get<1>(trans) + ", " + sz.name,
                sz.m, sz.n, sz.k,
                ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
                std::get<0>(trans), ACL_TRANS_N, ACL_TRANS_N,
                1.0, 0.0, true, "aclnnGemv"
            });
        }
    }

    // ====== aclblasCreateHandleForHgemv: FP16 x N x SMALL = 2 ======
    for (int i = 0; i < 2; ++i) {
        cases.push_back({
            "aclblasCreateHandleForHgemv",
            std::string("FP16, N, SMALL #") + std::to_string(i),
            kSmall.m, kSmall.n, kSmall.k,
            ACL_FLOAT16, ACL_FLOAT16, ACL_FLOAT16,
            ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
            1.0, 0.0, true, "aclnnGemv"
        });
    }

    // ====== aclblasS8gemv: INT8 x N x SMALL = 1 ======
    cases.push_back({
        "aclblasS8gemv",
        "INT8, N, SMALL",
        kSmall.m, kSmall.n, kSmall.k,
        ACL_INT8, ACL_INT8, ACL_INT32,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, false, "N/A (aclnn has no INT8 GEMV)"
    });

    // ====== aclblasCreateHandleForS8gemv: INT8 x N x SMALL = 1 ======
    cases.push_back({
        "aclblasCreateHandleForS8gemv",
        "INT8, N, SMALL",
        kSmall.m, kSmall.n, kSmall.k,
        ACL_INT8, ACL_INT8, ACL_INT32,
        ACL_TRANS_N, ACL_TRANS_N, ACL_TRANS_N,
        1.0, 0.0, false, "N/A (aclnn has no INT8 GEMV)"
    });

    return cases;
}
