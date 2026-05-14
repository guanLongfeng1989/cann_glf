#include "framework/test_result.h"
#include <sstream>

std::string ResultToString(const TestResult& r) {
    std::ostringstream oss;
    oss << "[" << (r.functionalPass ? "PASS" : "FAIL") << "] "
        << r.testName << " | " << r.scenario;
    if (r.isReplaceable) {
        oss << " | match=" << (r.resultMatch ? "YES" : "NO")
            << " | maxErr=" << r.maxError
            << " | blas=" << r.aclblasTimeMs << "ms"
            << " | nn=" << r.aclnnTotalMs << "ms"
            << " | speedup=" << r.speedupRatio;
    } else {
        oss << " | NOT_REPLACEABLE";
    }
    if (!r.errorMessage.empty()) {
        oss << " | ERROR: " << r.errorMessage;
    }
    return oss.str();
}
