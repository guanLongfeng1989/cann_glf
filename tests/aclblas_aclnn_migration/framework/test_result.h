#pragma once
#include <string>

struct TestResult {
    std::string testName;
    std::string interfaceName;
    std::string scenario;
    bool isReplaceable = false;

    // Functional verification
    bool functionalPass = false;
    bool resultMatch = false;
    double maxError = 0.0;
    double meanError = 0.0;

    // ACLBLAS performance
    double aclblasTimeMs = 0.0;

    // ACLNN performance (segmented)
    double aclnnPrepareMs = 0.0;
    double aclnnWorkspaceMs = 0.0;
    double aclnnExecuteMs = 0.0;
    double aclnnTotalMs = 0.0;
    double speedupRatio = 0.0;

    // Notes
    std::string notes;
    std::string errorMessage;
};

std::string ResultToString(const TestResult& r);
