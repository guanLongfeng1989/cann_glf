backend_e2e_st_test(neg_bf16_test
    CODEGEN neg_bf16_backend_generate.cpp
    KERNEL_SRC
        neg_bf16_test_kernel.cpp
        neg_bf16_test_tiling.cpp
        autofuse_tiling_data.h
    TEST_SRC test_e2e_neg_bf16_expect_kernel.cpp)