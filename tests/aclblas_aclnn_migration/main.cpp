#include <iostream>
#include "framework/test_context.h"

int main() {
    std::cout << "ACLBLAS to ACLNN Migration Test" << std::endl;
    std::cout << "================================" << std::endl;

    TestContext ctx;
    if (!ctx.Initialize(0)) {
        std::cerr << "Failed to initialize test context" << std::endl;
        return 1;
    }

    std::cout << "Device " << ctx.GetDeviceId() << " ready." << std::endl;
    ctx.Cleanup();
    return 0;
}
