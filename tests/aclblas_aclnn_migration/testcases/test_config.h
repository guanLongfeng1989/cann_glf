#pragma once
#include <string>
#include <vector>
#include "acl/acl.h"
#include "acl/ops/acl_cblas.h"

struct MatrixSize {
    int m, n, k;
    const char* name;
};

static constexpr MatrixSize kSmall  = {64,  64,  64,    "SMALL"};
static constexpr MatrixSize kMedium = {256, 256, 256,   "MEDIUM"};
static constexpr MatrixSize kLarge  = {1024, 512, 256,  "LARGE"};

struct TestCase {
    std::string name;
    std::string scenario;
    int m, n, k;
    aclDataType dtypeA;
    aclDataType dtypeB;
    aclDataType dtypeC;
    aclTransType transA;
    aclTransType transB;
    aclTransType transC;
    double alpha;
    double beta;
    bool isReplaceable;
    std::string aclnnAlternative;
};

std::vector<TestCase> GenerateAllTestCases();
